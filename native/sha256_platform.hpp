#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <stdexcept>

#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>
#else
#include <memory>
#include <openssl/crypto.h>
#include <openssl/evp.h>
#include <openssl/hmac.h>
#endif

namespace shieldtorch::detail {

using Sha256Digest = std::array<unsigned char, 32>;

#ifdef _WIN32
inline void check_cng(NTSTATUS status, const char* message) {
    if (status < 0) throw std::runtime_error(message);
}

inline ULONG cng_byte_count(std::size_t count) {
    if (count > (std::numeric_limits<ULONG>::max)()) {
        throw std::overflow_error("Windows CNG byte count exceeds ULONG");
    }
    return static_cast<ULONG>(count);
}

class Sha256 {
public:
    explicit Sha256(const unsigned char* key = nullptr, std::size_t key_size = 0) {
        check_cng(BCryptOpenAlgorithmProvider(&algorithm_.value, BCRYPT_SHA256_ALGORITHM, nullptr,
                                             key ? BCRYPT_ALG_HANDLE_HMAC_FLAG : 0),
                  "Windows CNG SHA-256 provider initialization failed");
        check_cng(BCryptCreateHash(algorithm_.value, &hash_.value, nullptr, 0,
                                   const_cast<PUCHAR>(key), cng_byte_count(key_size), 0),
                  "Windows CNG SHA-256 initialization failed");
    }
    Sha256(const Sha256&) = delete;
    Sha256& operator=(const Sha256&) = delete;

    void update(const unsigned char* data, std::size_t size) {
        check_cng(BCryptHashData(hash_.value, const_cast<PUCHAR>(data), cng_byte_count(size), 0),
                  "Windows CNG SHA-256 update failed");
    }

    void finish(Sha256Digest& result) {
        check_cng(BCryptFinishHash(hash_.value, result.data(), cng_byte_count(result.size()), 0),
                  "Windows CNG SHA-256 finalization failed");
    }

private:
    struct Algorithm {
        BCRYPT_ALG_HANDLE value = nullptr;
        ~Algorithm() { if (value) BCryptCloseAlgorithmProvider(value, 0); }
    } algorithm_;
    struct Hash {
        BCRYPT_HASH_HANDLE value = nullptr;
        ~Hash() { if (value) BCryptDestroyHash(value); }
    } hash_;
};

inline void hmac_sha256(const unsigned char* key, std::size_t key_size,
                        const unsigned char* input, std::size_t input_size, Sha256Digest& result) {
    Sha256 hash(key, key_size);
    hash.update(input, input_size);
    hash.finish(result);
}

inline void cleanse(void* data, std::size_t size) noexcept { SecureZeroMemory(data, size); }

// Used only to compare public file manifest digests, not authentication secrets.
inline bool digest_equal(const Sha256Digest& a, const Sha256Digest& b) noexcept { return a == b; }
#else
class Sha256 {
public:
    Sha256() : context_(EVP_MD_CTX_new(), EVP_MD_CTX_free) {
        if (!context_ || EVP_DigestInit_ex(context_.get(), EVP_sha256(), nullptr) != 1) {
            throw std::runtime_error("OpenSSL SHA-256 initialization failed");
        }
    }

    void update(const unsigned char* data, std::size_t size) {
        if (EVP_DigestUpdate(context_.get(), data, size) != 1) {
            throw std::runtime_error("OpenSSL SHA-256 update failed");
        }
    }

    void finish(Sha256Digest& result) {
        unsigned int length = 0;
        if (EVP_DigestFinal_ex(context_.get(), result.data(), &length) != 1 || length != result.size()) {
            throw std::runtime_error("OpenSSL SHA-256 finalization failed");
        }
    }

private:
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> context_;
};

inline void hmac_sha256(const unsigned char* key, std::size_t key_size,
                        const unsigned char* input, std::size_t input_size, Sha256Digest& result) {
    if (key_size > static_cast<std::size_t>((std::numeric_limits<int>::max)())) {
        throw std::overflow_error("OpenSSL HMAC key size exceeds int");
    }
    unsigned int length = 0;
    if (HMAC(EVP_sha256(), key, static_cast<int>(key_size), input, input_size, result.data(), &length) == nullptr ||
        length != result.size()) {
        throw std::runtime_error("OpenSSL could not derive the input basis");
    }
}

inline void cleanse(void* data, std::size_t size) noexcept { OPENSSL_cleanse(data, size); }

inline bool digest_equal(const Sha256Digest& a, const Sha256Digest& b) noexcept {
    return CRYPTO_memcmp(a.data(), b.data(), a.size()) == 0;
}
#endif

} // namespace shieldtorch::detail
