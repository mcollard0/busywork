#ifndef AMD_VULKAN_WORKER_H
#define AMD_VULKAN_WORKER_H

#include <cstdint>
#include <string>
#include <vector>

struct AmdVulkanContext;

enum class VulkanGpuVendor {
    AMD,
    Intel,
    Nvidia,
    Other
};

struct AmdVulkanDevice {
    uint32_t physicalDeviceIndex = 0;
    uint32_t vendorId = 0;
    VulkanGpuVendor vendor = VulkanGpuVendor::Other;
    std::string vendorName;
    std::string name;
    std::string pciBdf;
    bool isIntegrated = false;
    bool dedicatedComputeQueue = false;
};

std::vector<AmdVulkanDevice> enumerateVulkanComputeDevices( bool enableAmd = true,
                                                            bool enableIntel = true,
                                                            bool includeNvidiaFallback = false );
std::vector<AmdVulkanDevice> enumerateAmdVulkanDevices();
AmdVulkanContext* initAmdVulkan( uint32_t physicalDeviceIndex );
void cleanupAmdVulkan( AmdVulkanContext* context );
bool launchAmdVulkanKernel( AmdVulkanContext* context, int gridSize, int blockSize, int iterations );

#endif
