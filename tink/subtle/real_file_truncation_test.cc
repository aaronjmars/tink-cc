// Reproduction: DecryptingRandomAccessStream over a REAL file that is
// truncated on disk (truncate(2)) after the stream has been initialized.
// Uses the real AES-GCM-HKDF streaming AEAD and FileRandomAccessStream.

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <utility>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "tink/output_stream.h"
#include "tink/random_access_stream.h"
#include "tink/streaming_aead.h"
#include "tink/partial_key_access.h"
#include "tink/restricted_data.h"
#include "tink/streamingaead/aes_gcm_hkdf_streaming_key.h"
#include "tink/streamingaead/aes_gcm_hkdf_streaming_parameters.h"
#include "tink/streamingaead/internal/aes_ctr_hmac_streaming_impl.h"
#include "tink/streamingaead/internal/aes_gcm_hkdf_streaming.h"
#include "tink/subtle/common_enums.h"
#include "tink/subtle/random.h"
#include "tink/util/buffer.h"
#include "tink/util/file_output_stream.h"
#include "tink/util/file_random_access_stream.h"

namespace crypto {
namespace tink {
namespace subtle {
namespace {

// Layout with these params: ct segment 256, tag 16 -> pt segment 240.
// Header = 1 + 16 (salt) + 7 (nonce prefix) = 24, offset 0.
// Segment 0 plaintext = 240 - 24 = 216 bytes; segment k>=1 = 240 bytes.
// Plaintext 2000 bytes -> 216 + 7*240 = 1896, last segment 104 bytes ->
// 9 segments, ct size = 8*256 + 104 + 16 = 2168.
constexpr int kCtSegment = 256;
constexpr int kPtSize = 2000;
constexpr int kSeg0Pt = 216;
constexpr int kPtSeg = 240;

std::string TmpPath(const std::string& name) {
  const char* d = std::getenv("TEST_TMPDIR");
  return absl::StrCat(d ? d : "/tmp", "/", name);
}

std::unique_ptr<StreamingAead> MakeAead(bool use_ctr_hmac) {
  if (use_ctr_hmac) {
    crypto::tink::internal::AesCtrHmacStreaming::Params p;
    p.ikm = Random::GetRandomKeyBytes(16);
    p.hkdf_algo = SHA256;
    p.key_size = 16;
    p.ciphertext_segment_size = kCtSegment;
    p.ciphertext_offset = 0;
    p.tag_algo = SHA256;
    p.tag_size = 16;  // same layout as AES-GCM-HKDF: header 24, tag 16
    auto r = crypto::tink::internal::AesCtrHmacStreaming::New(std::move(p));
    EXPECT_TRUE(r.ok()) << r.status();
    return std::move(r.value());
  }
  auto params = AesGcmHkdfStreamingParameters::Builder()
                    .SetKeySizeInBytes(16)
                    .SetDerivedKeySizeInBytes(16)
                    .SetHashType(AesGcmHkdfStreamingParameters::HashType::kSha256)
                    .SetCiphertextSegmentSizeInBytes(kCtSegment)
                    .Build();
  EXPECT_TRUE(params.ok()) << params.status();
  auto key = AesGcmHkdfStreamingKey::Create(*params, RestrictedData(16),
                                            GetPartialKeyAccess());
  EXPECT_TRUE(key.ok()) << key.status();
  auto r = crypto::tink::internal::NewAesGcmHkdfStreaming(*key);
  EXPECT_TRUE(r.ok()) << r.status();
  return std::move(r.value());
}

void EncryptToFile(StreamingAead* aead, const std::string& pt,
                   const std::string& path) {
  int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
  ASSERT_GE(fd, 0);
  auto out = std::make_unique<util::FileOutputStream>(fd);
  auto enc = aead->NewEncryptingStream(std::move(out), "aad");
  ASSERT_TRUE(enc.ok()) << enc.status();
  int pos = 0;
  while (pos < static_cast<int>(pt.size())) {
    void* buf;
    auto n = (*enc)->Next(&buf);
    ASSERT_TRUE(n.ok()) << n.status();
    int c = std::min<int>(*n, pt.size() - pos);
    std::memcpy(buf, pt.data() + pos, c);
    pos += c;
    if (c < *n) (*enc)->BackUp(*n - c);
  }
  ASSERT_TRUE((*enc)->Close().ok());
}

std::unique_ptr<RandomAccessStream> OpenDec(StreamingAead* aead,
                                            const std::string& path) {
  int fd = open(path.c_str(), O_RDONLY);
  EXPECT_GE(fd, 0);
  auto src = std::make_unique<util::FileRandomAccessStream>(fd);
  auto dec = aead->NewDecryptingRandomAccessStream(std::move(src), "aad");
  EXPECT_TRUE(dec.ok()) << dec.status();
  return std::move(dec.value());
}

// Plaintext start offset of segment k.
int PtStart(int k) { return k == 0 ? 0 : kSeg0Pt + (k - 1) * kPtSeg; }

struct Result {
  absl::Status status;
  std::string bytes;  // only the bytes inside dest_buffer->size()
  std::string buffer_full;  // whole allocated buffer, to see bytes past size
};

Result DoRead(RandomAccessStream* s, int64_t pos, int count) {
  auto buf = std::move(util::Buffer::New(count).value());
  std::memset(buf->get_mem_block(), 0xEE, count);
  Result r;
  r.status = s->PRead(pos, count, buf.get());
  r.bytes.assign(buf->get_mem_block(), buf->size());
  r.buffer_full.assign(buf->get_mem_block(), count);
  return r;
}

// Describes how `got` (read at plaintext position `pos`) relates to `pt`.
void Describe(const std::string& label, const Result& r, int64_t pos,
              const std::string& pt) {
  int correct_prefix = 0;
  while (correct_prefix < static_cast<int>(r.bytes.size()) &&
         pos + correct_prefix < static_cast<int64_t>(pt.size()) &&
         r.bytes[correct_prefix] == pt[pos + correct_prefix]) {
    ++correct_prefix;
  }
  std::cout << "[" << label << "] status=" << r.status
            << " returned_size=" << r.bytes.size()
            << " correct_prefix=" << correct_prefix;
  if (correct_prefix < static_cast<int>(r.bytes.size())) {
    // Where do the wrong bytes come from?
    std::string tail = r.bytes.substr(correct_prefix);
    size_t src = pt.find(tail);
    std::cout << " WRONG_BYTES_INSIDE_RETURNED_SIZE=" << tail.size()
              << " wrong_bytes_equal_plaintext_at="
              << (src == std::string::npos ? std::string("not found")
                                           : absl::StrCat(src))
              << " (expected position " << pos + correct_prefix << ")";
  }
  std::cout << std::endl;
}

// A truncated stream must end in a real error (not OK, not OUT_OF_RANGE EOF),
// and every byte inside the returned size must be the true plaintext.
void ExpectSafe(const Result& r, int64_t pos, const std::string& pt) {
  EXPECT_FALSE(r.status.ok()) << "OK status on a truncated stream";
  EXPECT_NE(r.status.code(), absl::StatusCode::kOutOfRange)
      << "truncation reported as normal EOF";
  EXPECT_EQ(r.bytes, pt.substr(pos, r.bytes.size()))
      << "bytes inside the returned size are not the true plaintext";
}

// Param: false = AES-GCM-HKDF streaming, true = AES-CTR-HMAC streaming.
class RealFileTruncationTest : public ::testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    std::cout << (GetParam() ? "== AES-CTR-HMAC streaming" : "== AES-GCM-HKDF streaming") << std::endl;
    aead_ = MakeAead(GetParam());
    pt_ = Random::GetRandomBytes(kPtSize);
  }
  std::unique_ptr<StreamingAead> aead_;
  std::string pt_;
};

TEST_P(RealFileTruncationTest, Sanity) {
  std::string path = TmpPath("sanity.ct");
  EncryptToFile(aead_.get(), pt_, path);
  struct stat st;
  ASSERT_EQ(stat(path.c_str(), &st), 0);
  std::cout << "ciphertext size=" << st.st_size << std::endl;
  EXPECT_EQ(st.st_size, 2168);
  auto dec = OpenDec(aead_.get(), path);
  Result r = DoRead(dec.get(), 0, kPtSize);
  Describe("untouched file, PRead(0,2000)", r, 0, pt_);
  EXPECT_EQ(r.status.code(), absl::StatusCode::kOutOfRange);
  EXPECT_EQ(r.bytes, pt_);
}

// Truncate at a segment boundary after initialization (cut = start of seg 3).
TEST_P(RealFileTruncationTest, TruncateAtBoundaryAfterInit) {
  std::string path = TmpPath("boundary.ct");
  EncryptToFile(aead_.get(), pt_, path);
  auto dec = OpenDec(aead_.get(), path);
  // Initialize: size() reads the header and caches segment_count_ = 9.
  auto sz = dec->size();
  ASSERT_TRUE(sz.ok());
  std::cout << "plaintext size before truncation=" << *sz << std::endl;
  ASSERT_EQ(truncate(path.c_str(), 3 * kCtSegment), 0);
  std::cout << "file truncated on disk to " << 3 * kCtSegment
            << " bytes (segments 0..2 kept, 3..8 gone)" << std::endl;

  // 1) Whole-stream read.
  Result r = DoRead(dec.get(), 0, kPtSize);
  Describe("PRead(0,2000)", r, 0, pt_);
  std::string seg2 = pt_.substr(PtStart(2), kPtSeg);
  bool seg2_repeated =
      r.bytes.size() == static_cast<size_t>(PtStart(4)) &&
      r.bytes.substr(PtStart(3), kPtSeg) == seg2;
  std::cout << "  bytes at segment 3's position are a copy of segment 2: "
            << (seg2_repeated ? "YES" : "no") << std::endl;
  ExpectSafe(r, 0, pt_);
  EXPECT_FALSE(seg2_repeated) << "stale plaintext returned as valid data";

  // 2) A small read that spans the end of seg 2 into seg 3.
  Result r2 = DoRead(dec.get(), PtStart(3) - 10, 50);
  Describe("PRead(686,50)", r2, PtStart(3) - 10, pt_);
  ExpectSafe(r2, PtStart(3) - 10, pt_);

  // 3) Read that starts exactly at seg 3.
  Result r3 = DoRead(dec.get(), PtStart(3), 100);
  Describe("PRead(696,100)", r3, PtStart(3), pt_);
  ExpectSafe(r3, PtStart(3), pt_);

  // 4) Read that starts inside seg 3.
  Result r4 = DoRead(dec.get(), PtStart(3) + 4, 100);
  Describe("PRead(700,100)", r4, PtStart(3) + 4, pt_);
  ExpectSafe(r4, PtStart(3) + 4, pt_);

  // 5) Read that spans seg 2 -> seg 3 with count bigger than what remains of
  //    seg 2 plus a full segment: does OK come back?
  Result r5 = DoRead(dec.get(), PtStart(2), 300);
  Describe("PRead(456,300)", r5, PtStart(2), pt_);
  ExpectSafe(r5, PtStart(2), pt_);

  // 6) count ends inside the stale copy -> OK status?
  Result r6 = DoRead(dec.get(), PtStart(2), 250);
  Describe("PRead(456,250)", r6, PtStart(2), pt_);
  ExpectSafe(r6, PtStart(2), pt_);
}

// Truncate in the middle of a segment after initialization.
TEST_P(RealFileTruncationTest, TruncateMidSegmentAfterInit) {
  std::string path = TmpPath("mid.ct");
  EncryptToFile(aead_.get(), pt_, path);
  auto dec = OpenDec(aead_.get(), path);
  ASSERT_TRUE(dec->size().ok());
  ASSERT_EQ(truncate(path.c_str(), 3 * kCtSegment + 100), 0);
  Result r = DoRead(dec.get(), 0, kPtSize);
  Describe("mid-seg cut, PRead(0,2000)", r, 0, pt_);
  ExpectSafe(r, 0, pt_);
}

// Truncate at a segment boundary BEFORE the stream is opened.
TEST_P(RealFileTruncationTest, TruncateAtBoundaryBeforeOpen) {
  std::string path = TmpPath("before.ct");
  EncryptToFile(aead_.get(), pt_, path);
  ASSERT_EQ(truncate(path.c_str(), 3 * kCtSegment), 0);
  auto dec = OpenDec(aead_.get(), path);
  Result r = DoRead(dec.get(), 0, kPtSize);
  Describe("cut before open, PRead(0,2000)", r, 0, pt_);
  ExpectSafe(r, 0, pt_);
}

TEST_P(RealFileTruncationTest, TruncateMidSegmentBeforeOpen) {
  std::string path = TmpPath("before_mid.ct");
  EncryptToFile(aead_.get(), pt_, path);
  ASSERT_EQ(truncate(path.c_str(), 3 * kCtSegment + 100), 0);
  auto dec = OpenDec(aead_.get(), path);
  Result r = DoRead(dec.get(), 0, kPtSize);
  Describe("mid-seg cut before open, PRead(0,2000)", r, 0, pt_);
  ExpectSafe(r, 0, pt_);
}

INSTANTIATE_TEST_SUITE_P(BothStreamingAeads, RealFileTruncationTest,
                         ::testing::Bool());

}  // namespace
}  // namespace subtle
}  // namespace tink
}  // namespace crypto
