#pragma once
// The few NGX declarations needed to talk to the DLSS runtime that is installed with the NVIDIA driver.
// Written from the documented parameter names; no NVIDIA source or binary is part of this repository.
#include <vulkan/vulkan_core.h>
struct ID3D11Resource;
struct ID3D12Resource;

typedef unsigned int NgxResult;

// The runtime marks errors in the upper bits of the result.
inline bool ngxOk(NgxResult r) { return (r & 0xFFF00000u) != 0xBAD00000u; }

struct NgxParameter { // key/value store owned by the runtime; the virtual order matters
    virtual void Set(const char*, unsigned long long) = 0;
    virtual void Set(const char*, float) = 0;
    virtual void Set(const char*, double) = 0;
    virtual void Set(const char*, unsigned int) = 0;
    virtual void Set(const char*, int) = 0;
    virtual void Set(const char*, ID3D11Resource*) = 0;
    virtual void Set(const char*, ID3D12Resource*) = 0;
    virtual void Set(const char*, void*) = 0;
    virtual NgxResult Get(const char*, unsigned long long*) const = 0;
    virtual NgxResult Get(const char*, float*) const = 0;
    virtual NgxResult Get(const char*, double*) const = 0;
    virtual NgxResult Get(const char*, unsigned int*) const = 0;
    virtual NgxResult Get(const char*, int*) const = 0;
    virtual NgxResult Get(const char*, ID3D11Resource**) const = 0;
    virtual NgxResult Get(const char*, ID3D12Resource**) const = 0;
    virtual NgxResult Get(const char*, void**) const = 0;
    virtual void Reset() = 0;
};
struct NgxHandle {
    unsigned int id;
};
struct NgxImageInfo {
    VkImageView view;
    VkImage image;
    VkImageSubresourceRange range;
    VkFormat format;
    unsigned int width, height;
};
struct NgxBufferInfo {
    VkBuffer buffer;
    unsigned int size;
};
struct NgxResource {
    union {
        NgxImageInfo image;
        NgxBufferInfo buffer;
    };
    int type;
    bool readWrite;
}; // type 0: image view
struct NgxCommonInfo {
    const wchar_t* const* paths;
    unsigned pathCount;
    void* internal;
    void (*log)(const char*, int, int);
    int logLevel;
    bool disableOtherSinks;
};
