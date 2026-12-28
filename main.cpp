// Standalone repro: NVIDIA DLSS Ray Reconstruction (DLSS-RR) on Vulkan declares a wrong old layout
// for some of its internal images.
//
// The program creates one DLSS-RR (or, as a control, one DLSS Super Resolution) feature on an offscreen
// Vulkan device and evaluates it a few times. It wraps vkGetInstanceProcAddr/vkGetDeviceProcAddr given to
// NGX, so it sees every image NGX creates and every pipeline barrier NGX records, and checks that the old
// layout of each barrier matches the layout the image is actually in. The Khronos validation layer, when
// available, independently reports the same problem at submission.

#include <windows.h>

#include <psapi.h>

#include <vulkan/vulkan.h>

#include <nvsdk_ngx_vk.h>
#include <nvsdk_ngx_helpers_vk.h>
#include <nvsdk_ngx_helpers_dlssd_vk.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

constexpr int ExitCorrect = 0;
constexpr int ExitWrongLayout = 1;
constexpr int ExitError = 2;

constexpr uint32_t NvidiaVendorId = 0x10DE;
constexpr uint32_t Width = 640;
constexpr uint32_t Height = 360;
constexpr uint32_t DefaultFrames = 4;
constexpr const char* ProjectId = "68aa570a-9f78-4565-92b2-69c986fc51b3";
constexpr const char* ValidationLayerName = "VK_LAYER_KHRONOS_validation";

enum class Feature
{
    RayReconstruction,
    SuperResolution,
};

struct Options
{
    Feature Feat = Feature::RayReconstruction;
    int Adapter = -1;
    uint32_t Frames = DefaultFrames;
    bool Validation = true;
    bool ListAdapters = false;
    bool Help = false;
};

struct Failure : std::runtime_error
{
    using std::runtime_error::runtime_error;
};

void Check(VkResult Result, const char* What)
{
    if (Result != VK_SUCCESS)
        throw Failure{std::string{What} + " failed with VkResult " + std::to_string(static_cast<int>(Result))};
}

void CheckNGX(NVSDK_NGX_Result Result, const char* What)
{
    if (NVSDK_NGX_FAILED(Result))
    {
        char Code[16];
        std::snprintf(Code, sizeof(Code), "0x%08X", static_cast<unsigned>(Result));
        throw Failure{std::string{What} + " failed with NGX result " + Code};
    }
}

const char* LayoutName(VkImageLayout Layout)
{
    switch (Layout)
    {
        case VK_IMAGE_LAYOUT_UNDEFINED: return "UNDEFINED";
        case VK_IMAGE_LAYOUT_GENERAL: return "GENERAL";
        case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL: return "COLOR_ATTACHMENT_OPTIMAL";
        case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL: return "SHADER_READ_ONLY_OPTIMAL";
        case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL: return "TRANSFER_SRC_OPTIMAL";
        case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL: return "TRANSFER_DST_OPTIMAL";
        case VK_IMAGE_LAYOUT_PREINITIALIZED: return "PREINITIALIZED";
        default: return "OTHER";
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Tracking of the images NGX creates and the barriers it records, in recording order.
// Every command buffer of this program is submitted and waited for before the next one is recorded, so the
// recording order is also the execution order.

struct TrackedImage
{
    std::string Name;
    std::string CreatedIn;
    VkFormat Format = VK_FORMAT_UNDEFINED;
    VkExtent3D Extent{};
    VkImageLayout InitialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageLayout CurrentLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    uint32_t MipLevels = 1;
    uint32_t ArrayLayers = 1;
    bool Reported = false;
};

struct LayoutFinding
{
    std::string Phase;
    VkImage Image = VK_NULL_HANDLE;
    std::string Name;
    std::string CreatedIn;
    VkFormat Format = VK_FORMAT_UNDEFINED;
    VkExtent3D Extent{};
    VkImageLayout ActualLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageLayout DeclaredOldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageLayout NewLayout = VK_IMAGE_LAYOUT_UNDEFINED;
};

struct Tracker
{
    std::mutex Mutex;
    std::map<VkImage, TrackedImage> Images;
    std::vector<LayoutFinding> Findings;
    std::string Phase = "setup";
    size_t CreatedImages = 0;
    size_t Barriers = 0;

    void OnBarrier(VkImage Image, VkImageLayout OldLayout, VkImageLayout NewLayout)
    {
        std::lock_guard<std::mutex> Lock{Mutex};
        auto It = Images.find(Image);
        if (It == Images.end())
            return; // Not an NGX image (for example, an application input or output)
        ++Barriers;
        TrackedImage& Img = It->second;
        // UNDEFINED as the old layout is always valid: it discards the contents.
        if (OldLayout != VK_IMAGE_LAYOUT_UNDEFINED && OldLayout != Img.CurrentLayout && !Img.Reported)
        {
            Findings.push_back({Phase, Image, Img.Name, Img.CreatedIn, Img.Format, Img.Extent, Img.CurrentLayout, OldLayout, NewLayout});
            Img.Reported = true;
        }
        Img.CurrentLayout = NewLayout;
    }
};

Tracker g_Tracker;

PFN_vkGetInstanceProcAddr g_RealGetInstanceProcAddr = nullptr;
PFN_vkGetDeviceProcAddr g_RealGetDeviceProcAddr = nullptr;
PFN_vkCreateImage g_RealCreateImage = nullptr;
PFN_vkDestroyImage g_RealDestroyImage = nullptr;
PFN_vkSetDebugUtilsObjectNameEXT g_RealSetDebugUtilsObjectName = nullptr;
PFN_vkCmdPipelineBarrier g_RealCmdPipelineBarrier = nullptr;
PFN_vkCmdPipelineBarrier2 g_RealCmdPipelineBarrier2 = nullptr;

VKAPI_ATTR VkResult VKAPI_CALL HookCreateImage(VkDevice Device, const VkImageCreateInfo* pCreateInfo, const VkAllocationCallbacks* pAllocator, VkImage* pImage)
{
    const VkResult Result = g_RealCreateImage(Device, pCreateInfo, pAllocator, pImage);
    if (Result == VK_SUCCESS)
    {
        std::lock_guard<std::mutex> Lock{g_Tracker.Mutex};
        TrackedImage& Img = g_Tracker.Images[*pImage];
        Img = {};
        Img.CreatedIn = g_Tracker.Phase;
        Img.Format = pCreateInfo->format;
        Img.Extent = pCreateInfo->extent;
        Img.InitialLayout = pCreateInfo->initialLayout;
        Img.CurrentLayout = pCreateInfo->initialLayout;
        Img.MipLevels = pCreateInfo->mipLevels;
        Img.ArrayLayers = pCreateInfo->arrayLayers;
        ++g_Tracker.CreatedImages;
    }
    return Result;
}

VKAPI_ATTR void VKAPI_CALL HookDestroyImage(VkDevice Device, VkImage Image, const VkAllocationCallbacks* pAllocator)
{
    {
        std::lock_guard<std::mutex> Lock{g_Tracker.Mutex};
        g_Tracker.Images.erase(Image);
    }
    g_RealDestroyImage(Device, Image, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL HookSetDebugUtilsObjectName(VkDevice Device, const VkDebugUtilsObjectNameInfoEXT* pNameInfo)
{
    if (pNameInfo->objectType == VK_OBJECT_TYPE_IMAGE && pNameInfo->pObjectName != nullptr)
    {
        std::lock_guard<std::mutex> Lock{g_Tracker.Mutex};
        auto It = g_Tracker.Images.find(reinterpret_cast<VkImage>(pNameInfo->objectHandle));
        if (It != g_Tracker.Images.end())
            It->second.Name = pNameInfo->pObjectName;
    }
    return g_RealSetDebugUtilsObjectName(Device, pNameInfo);
}

VKAPI_ATTR void VKAPI_CALL HookCmdPipelineBarrier(VkCommandBuffer CommandBuffer, VkPipelineStageFlags SrcStageMask, VkPipelineStageFlags DstStageMask,
                                                  VkDependencyFlags DependencyFlags, uint32_t MemoryBarrierCount, const VkMemoryBarrier* pMemoryBarriers,
                                                  uint32_t BufferMemoryBarrierCount, const VkBufferMemoryBarrier* pBufferMemoryBarriers,
                                                  uint32_t ImageMemoryBarrierCount, const VkImageMemoryBarrier* pImageMemoryBarriers)
{
    for (uint32_t i = 0; i < ImageMemoryBarrierCount; ++i)
        g_Tracker.OnBarrier(pImageMemoryBarriers[i].image, pImageMemoryBarriers[i].oldLayout, pImageMemoryBarriers[i].newLayout);
    g_RealCmdPipelineBarrier(CommandBuffer, SrcStageMask, DstStageMask, DependencyFlags, MemoryBarrierCount, pMemoryBarriers,
                             BufferMemoryBarrierCount, pBufferMemoryBarriers, ImageMemoryBarrierCount, pImageMemoryBarriers);
}

VKAPI_ATTR void VKAPI_CALL HookCmdPipelineBarrier2(VkCommandBuffer CommandBuffer, const VkDependencyInfo* pDependencyInfo)
{
    for (uint32_t i = 0; i < pDependencyInfo->imageMemoryBarrierCount; ++i)
    {
        const VkImageMemoryBarrier2& Barrier = pDependencyInfo->pImageMemoryBarriers[i];
        g_Tracker.OnBarrier(Barrier.image, Barrier.oldLayout, Barrier.newLayout);
    }
    g_RealCmdPipelineBarrier2(CommandBuffer, pDependencyInfo);
}

PFN_vkVoidFunction HookFor(const char* pName)
{
    if (std::strcmp(pName, "vkCreateImage") == 0 && g_RealCreateImage)
        return reinterpret_cast<PFN_vkVoidFunction>(&HookCreateImage);
    if (std::strcmp(pName, "vkDestroyImage") == 0 && g_RealDestroyImage)
        return reinterpret_cast<PFN_vkVoidFunction>(&HookDestroyImage);
    if (std::strcmp(pName, "vkSetDebugUtilsObjectNameEXT") == 0 && g_RealSetDebugUtilsObjectName)
        return reinterpret_cast<PFN_vkVoidFunction>(&HookSetDebugUtilsObjectName);
    if (std::strcmp(pName, "vkCmdPipelineBarrier") == 0 && g_RealCmdPipelineBarrier)
        return reinterpret_cast<PFN_vkVoidFunction>(&HookCmdPipelineBarrier);
    if ((std::strcmp(pName, "vkCmdPipelineBarrier2") == 0 || std::strcmp(pName, "vkCmdPipelineBarrier2KHR") == 0) && g_RealCmdPipelineBarrier2)
        return reinterpret_cast<PFN_vkVoidFunction>(&HookCmdPipelineBarrier2);
    return nullptr;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL HookGetDeviceProcAddr(VkDevice Device, const char* pName)
{
    if (PFN_vkVoidFunction Hook = HookFor(pName))
        return Hook;
    return g_RealGetDeviceProcAddr(Device, pName);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL HookGetInstanceProcAddr(VkInstance Instance, const char* pName)
{
    if (std::strcmp(pName, "vkGetDeviceProcAddr") == 0)
        return reinterpret_cast<PFN_vkVoidFunction>(&HookGetDeviceProcAddr);
    if (PFN_vkVoidFunction Hook = HookFor(pName))
        return Hook;
    return g_RealGetInstanceProcAddr(Instance, pName);
}

// ---------------------------------------------------------------------------------------------------------------
// Validation layer messages

struct ValidationMessage
{
    std::string Phase;
    std::string Id;
    std::string Text;
    bool InvolvesNGXObject = false;
};

std::mutex g_ValidationMutex;
std::vector<ValidationMessage> g_ValidationErrors;

VKAPI_ATTR VkBool32 VKAPI_CALL DebugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT Severity, VkDebugUtilsMessageTypeFlagsEXT,
                                             const VkDebugUtilsMessengerCallbackDataEXT* pData, void*)
{
    if ((Severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) == 0)
        return VK_FALSE;
    ValidationMessage Msg;
    Msg.Id = pData->pMessageIdName != nullptr ? pData->pMessageIdName : "";
    Msg.Text = pData->pMessage != nullptr ? pData->pMessage : "";
    for (uint32_t i = 0; i < pData->objectCount; ++i)
    {
        const char* Name = pData->pObjects[i].pObjectName;
        if (Name != nullptr && std::strncmp(Name, "nv.ngx.", 7) == 0)
            Msg.InvolvesNGXObject = true;
    }
    {
        std::lock_guard<std::mutex> Lock{g_Tracker.Mutex};
        Msg.Phase = g_Tracker.Phase;
    }
    std::lock_guard<std::mutex> Lock{g_ValidationMutex};
    g_ValidationErrors.push_back(std::move(Msg));
    return VK_FALSE;
}

void SetPhase(const std::string& Phase)
{
    std::lock_guard<std::mutex> Lock{g_Tracker.Mutex};
    g_Tracker.Phase = Phase;
}

// ---------------------------------------------------------------------------------------------------------------

void PrintUsage()
{
    std::printf(
        "Usage: vk_rr_layout_repro [--feature rr|sr] [--frames N] [--adapter N] [--no-validation]\n"
        "                          [--list-adapters] [--help]\n"
        "  --feature rr       DLSS Ray Reconstruction (default)\n"
        "  --feature sr       DLSS Super Resolution, used as a control\n"
        "  --frames N         number of evaluations (default %u)\n"
        "  --adapter N        Vulkan physical device index (default: first NVIDIA GPU)\n"
        "  --no-validation    do not enable VK_LAYER_KHRONOS_validation\n"
        "Exit codes: 0 correct layouts, 1 NGX declared a wrong old layout, 2 error or unsupported.\n",
        DefaultFrames);
}

bool ParseOptions(int argc, char** argv, Options& Opts)
{
    for (int i = 1; i < argc; ++i)
    {
        const std::string Arg = argv[i];
        const bool HasValue = i + 1 < argc;
        if (Arg == "--feature" && HasValue)
        {
            const std::string Value = argv[++i];
            if (Value == "rr")
                Opts.Feat = Feature::RayReconstruction;
            else if (Value == "sr")
                Opts.Feat = Feature::SuperResolution;
            else
                return false;
        }
        else if (Arg == "--frames" && HasValue)
        {
            const long Value = std::strtol(argv[++i], nullptr, 10);
            if (Value <= 0)
                return false;
            Opts.Frames = static_cast<uint32_t>(Value);
        }
        else if (Arg == "--adapter" && HasValue)
            Opts.Adapter = std::atoi(argv[++i]);
        else if (Arg == "--no-validation")
            Opts.Validation = false;
        else if (Arg == "--list-adapters")
            Opts.ListAdapters = true;
        else if (Arg == "--help")
            Opts.Help = true;
        else
            return false;
    }
    return true;
}

NVSDK_NGX_FeatureDiscoveryInfo MakeDiscoveryInfo(Feature Feat)
{
    NVSDK_NGX_FeatureDiscoveryInfo Info{};
    Info.SDKVersion = NVSDK_NGX_Version_API;
    Info.FeatureID = Feat == Feature::RayReconstruction ? NVSDK_NGX_Feature_RayReconstruction : NVSDK_NGX_Feature_SuperSampling;
    Info.Identifier.IdentifierType = NVSDK_NGX_Application_Identifier_Type_Project_Id;
    Info.Identifier.v.ProjectDesc.ProjectId = ProjectId;
    Info.Identifier.v.ProjectDesc.EngineType = NVSDK_NGX_ENGINE_TYPE_CUSTOM;
    Info.Identifier.v.ProjectDesc.EngineVersion = "1.0";
    Info.ApplicationDataPath = L".";
    return Info;
}

std::string ModuleVersion(const wchar_t* Path)
{
    DWORD Handle = 0;
    const DWORD Size = GetFileVersionInfoSizeW(Path, &Handle);
    if (Size == 0)
        return "unknown";
    std::vector<char> Data(Size);
    VS_FIXEDFILEINFO* Info = nullptr;
    UINT InfoSize = 0;
    if (!GetFileVersionInfoW(Path, 0, Size, Data.data()) || !VerQueryValueW(Data.data(), L"\\", reinterpret_cast<void**>(&Info), &InfoSize))
        return "unknown";
    char Version[64];
    std::snprintf(Version, sizeof(Version), "%u.%u.%u.%u", HIWORD(Info->dwFileVersionMS), LOWORD(Info->dwFileVersionMS),
                  HIWORD(Info->dwFileVersionLS), LOWORD(Info->dwFileVersionLS));
    return Version;
}

void PrintLoadedNGXModules()
{
    HMODULE Modules[1024];
    DWORD Needed = 0;
    if (!K32EnumProcessModules(GetCurrentProcess(), Modules, sizeof(Modules), &Needed))
        return;
    const DWORD Count = std::min<DWORD>(Needed / sizeof(HMODULE), static_cast<DWORD>(std::size(Modules)));
    for (DWORD i = 0; i < Count; ++i)
    {
        wchar_t Path[MAX_PATH];
        if (GetModuleFileNameW(Modules[i], Path, MAX_PATH) == 0)
            continue;
        std::wstring Lower = Path;
        std::transform(Lower.begin(), Lower.end(), Lower.begin(), ::towlower);
        if (Lower.find(L"nvngx_dlss") == std::wstring::npos)
            continue;
        std::printf("Loaded NGX feature module: %ls (%s)\n", Path, ModuleVersion(Path).c_str());
    }
}

struct Image
{
    VkImage Handle = VK_NULL_HANDLE;
    VkDeviceMemory Memory = VK_NULL_HANDLE;
    VkImageView View = VK_NULL_HANDLE;
    VkFormat Format = VK_FORMAT_UNDEFINED;
    VkImageLayout Layout = VK_IMAGE_LAYOUT_UNDEFINED;
    bool Output = false;
};

class Repro
{
public:
    explicit Repro(const Options& Opts) :
        m_Opts{Opts} {}

    ~Repro() { Destroy(); }

    int Run();

private:
    void CreateInstance();
    VkPhysicalDevice SelectPhysicalDevice();
    void CreateDevice();
    void InitNGX();
    Image CreateImage(VkFormat Format, bool Output);
    void InitializeImages();
    void BeginCommands();
    void SubmitAndWait();
    void CreateFeature();
    void Evaluate(uint32_t Frame);
    NVSDK_NGX_Resource_VK Resource(const Image& Img) const;
    void Destroy();

    Options m_Opts;
    bool m_ValidationEnabled = false;
    VkInstance m_Instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT m_Messenger = VK_NULL_HANDLE;
    VkPhysicalDevice m_PhysicalDevice = VK_NULL_HANDLE;
    VkDevice m_Device = VK_NULL_HANDLE;
    uint32_t m_QueueFamily = 0;
    VkQueue m_Queue = VK_NULL_HANDLE;
    VkCommandPool m_CommandPool = VK_NULL_HANDLE;
    VkCommandBuffer m_CommandBuffer = VK_NULL_HANDLE;
    VkFence m_Fence = VK_NULL_HANDLE;
    std::vector<Image> m_Images;
    bool m_NGXInitialized = false;
    NVSDK_NGX_Parameter* m_Params = nullptr;
    NVSDK_NGX_Handle* m_Feature = nullptr;
    float m_WorldToView[16]{};
    float m_ViewToClip[16]{};

    enum ImageIndex : size_t
    {
        Color,
        DiffuseAlbedo,
        SpecularAlbedo,
        Normals,
        Roughness,
        Depth,
        Motion,
        Output,
        ImageCount
    };
};

void Repro::CreateInstance()
{
    const NVSDK_NGX_FeatureDiscoveryInfo Info = MakeDiscoveryInfo(m_Opts.Feat);
    uint32_t NGXCount = 0;
    VkExtensionProperties* NGXExtensions = nullptr;
    CheckNGX(NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements(&Info, &NGXCount, &NGXExtensions), "NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements");

    std::vector<std::string> Names;
    for (uint32_t i = 0; i < NGXCount; ++i)
        Names.emplace_back(NGXExtensions[i].extensionName);
    Names.emplace_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    std::sort(Names.begin(), Names.end());
    Names.erase(std::unique(Names.begin(), Names.end()), Names.end());
    std::vector<const char*> Extensions;
    for (const std::string& Name : Names)
        Extensions.push_back(Name.c_str());

    std::vector<const char*> Layers;
    if (m_Opts.Validation)
    {
        uint32_t LayerCount = 0;
        vkEnumerateInstanceLayerProperties(&LayerCount, nullptr);
        std::vector<VkLayerProperties> Available(LayerCount);
        vkEnumerateInstanceLayerProperties(&LayerCount, Available.data());
        m_ValidationEnabled = std::any_of(Available.begin(), Available.end(), [](const VkLayerProperties& Layer) {
            return std::strcmp(Layer.layerName, ValidationLayerName) == 0;
        });
        if (m_ValidationEnabled)
            Layers.push_back(ValidationLayerName);
        else
            std::printf("Note: %s is not installed; only the barrier tracker runs.\n", ValidationLayerName);
    }

    VkApplicationInfo AppInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    AppInfo.pApplicationName = "vk_rr_layout_repro";
    AppInfo.apiVersion = VK_API_VERSION_1_3;

    VkDebugUtilsMessengerCreateInfoEXT MessengerCI{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
    MessengerCI.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    MessengerCI.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT;
    MessengerCI.pfnUserCallback = DebugCallback;

    VkInstanceCreateInfo CI{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    CI.pApplicationInfo = &AppInfo;
    CI.enabledExtensionCount = static_cast<uint32_t>(Extensions.size());
    CI.ppEnabledExtensionNames = Extensions.data();
    CI.enabledLayerCount = static_cast<uint32_t>(Layers.size());
    CI.ppEnabledLayerNames = Layers.data();
    Check(vkCreateInstance(&CI, nullptr, &m_Instance), "vkCreateInstance");

    if (m_ValidationEnabled)
    {
        auto CreateMessenger = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(vkGetInstanceProcAddr(m_Instance, "vkCreateDebugUtilsMessengerEXT"));
        Check(CreateMessenger(m_Instance, &MessengerCI, nullptr, &m_Messenger), "vkCreateDebugUtilsMessengerEXT");
    }
}

VkPhysicalDevice Repro::SelectPhysicalDevice()
{
    uint32_t Count = 0;
    Check(vkEnumeratePhysicalDevices(m_Instance, &Count, nullptr), "vkEnumeratePhysicalDevices");
    std::vector<VkPhysicalDevice> Devices(Count);
    Check(vkEnumeratePhysicalDevices(m_Instance, &Count, Devices.data()), "vkEnumeratePhysicalDevices");

    VkPhysicalDevice Selected = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < Count; ++i)
    {
        VkPhysicalDeviceProperties Props{};
        vkGetPhysicalDeviceProperties(Devices[i], &Props);
        if (m_Opts.ListAdapters)
            std::printf("Adapter %u: %s (vendor=0x%04X, device=0x%04X, driver version=0x%08X)\n", i, Props.deviceName, Props.vendorID,
                        Props.deviceID, Props.driverVersion);
        const bool Match = m_Opts.Adapter >= 0 ? static_cast<uint32_t>(m_Opts.Adapter) == i : Props.vendorID == NvidiaVendorId;
        if (Match && Selected == VK_NULL_HANDLE)
            Selected = Devices[i];
    }
    return Selected;
}

void Repro::CreateDevice()
{
    m_PhysicalDevice = SelectPhysicalDevice();
    if (m_PhysicalDevice == VK_NULL_HANDLE)
        throw Failure{"No matching Vulkan physical device (an NVIDIA RTX GPU is required)"};

    VkPhysicalDeviceDriverProperties DriverProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    VkPhysicalDeviceProperties2 Props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &DriverProps};
    vkGetPhysicalDeviceProperties2(m_PhysicalDevice, &Props);
    std::printf("Device: %s, driver %s %s, Vulkan %u.%u.%u\n", Props.properties.deviceName, DriverProps.driverName, DriverProps.driverInfo,
                VK_API_VERSION_MAJOR(Props.properties.apiVersion), VK_API_VERSION_MINOR(Props.properties.apiVersion),
                VK_API_VERSION_PATCH(Props.properties.apiVersion));

    uint32_t FamilyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(m_PhysicalDevice, &FamilyCount, nullptr);
    std::vector<VkQueueFamilyProperties> Families(FamilyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(m_PhysicalDevice, &FamilyCount, Families.data());
    const VkQueueFlags Required = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
    auto Family = std::find_if(Families.begin(), Families.end(), [Required](const VkQueueFamilyProperties& F) { return (F.queueFlags & Required) == Required; });
    if (Family == Families.end())
        throw Failure{"No graphics and compute queue family"};
    m_QueueFamily = static_cast<uint32_t>(Family - Families.begin());

    const NVSDK_NGX_FeatureDiscoveryInfo Info = MakeDiscoveryInfo(m_Opts.Feat);
    uint32_t NGXCount = 0;
    VkExtensionProperties* NGXExtensions = nullptr;
    CheckNGX(NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements(m_Instance, m_PhysicalDevice, &Info, &NGXCount, &NGXExtensions),
             "NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements");
    std::vector<const char*> Extensions;
    for (uint32_t i = 0; i < NGXCount; ++i)
        Extensions.push_back(NGXExtensions[i].extensionName);

    // NGX queries buffer device addresses of its internal buffers.
    VkPhysicalDeviceVulkan12Features Features12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceFeatures2 Features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &Features12};
    vkGetPhysicalDeviceFeatures2(m_PhysicalDevice, &Features);
    if (!Features12.bufferDeviceAddress)
        throw Failure{"bufferDeviceAddress is not supported"};
    VkPhysicalDeviceVulkan12Features Enabled12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    Enabled12.bufferDeviceAddress = VK_TRUE;

    const float Priority = 1.0f;
    VkDeviceQueueCreateInfo QueueCI{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    QueueCI.queueFamilyIndex = m_QueueFamily;
    QueueCI.queueCount = 1;
    QueueCI.pQueuePriorities = &Priority;

    VkDeviceCreateInfo CI{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &Enabled12};
    CI.queueCreateInfoCount = 1;
    CI.pQueueCreateInfos = &QueueCI;
    CI.enabledExtensionCount = static_cast<uint32_t>(Extensions.size());
    CI.ppEnabledExtensionNames = Extensions.data();
    Check(vkCreateDevice(m_PhysicalDevice, &CI, nullptr, &m_Device), "vkCreateDevice");
    vkGetDeviceQueue(m_Device, m_QueueFamily, 0, &m_Queue);

    VkCommandPoolCreateInfo PoolCI{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    PoolCI.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    PoolCI.queueFamilyIndex = m_QueueFamily;
    Check(vkCreateCommandPool(m_Device, &PoolCI, nullptr, &m_CommandPool), "vkCreateCommandPool");
    VkCommandBufferAllocateInfo AllocInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    AllocInfo.commandPool = m_CommandPool;
    AllocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    AllocInfo.commandBufferCount = 1;
    Check(vkAllocateCommandBuffers(m_Device, &AllocInfo, &m_CommandBuffer), "vkAllocateCommandBuffers");
    VkFenceCreateInfo FenceCI{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    Check(vkCreateFence(m_Device, &FenceCI, nullptr, &m_Fence), "vkCreateFence");
}

void Repro::InitNGX()
{
    // NGX gets wrapped entry points: everything it creates and records goes through the tracker.
    g_RealGetInstanceProcAddr = vkGetInstanceProcAddr;
    g_RealGetDeviceProcAddr = reinterpret_cast<PFN_vkGetDeviceProcAddr>(vkGetInstanceProcAddr(m_Instance, "vkGetDeviceProcAddr"));
    g_RealCreateImage = reinterpret_cast<PFN_vkCreateImage>(g_RealGetDeviceProcAddr(m_Device, "vkCreateImage"));
    g_RealDestroyImage = reinterpret_cast<PFN_vkDestroyImage>(g_RealGetDeviceProcAddr(m_Device, "vkDestroyImage"));
    g_RealSetDebugUtilsObjectName = reinterpret_cast<PFN_vkSetDebugUtilsObjectNameEXT>(g_RealGetDeviceProcAddr(m_Device, "vkSetDebugUtilsObjectNameEXT"));
    g_RealCmdPipelineBarrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(g_RealGetDeviceProcAddr(m_Device, "vkCmdPipelineBarrier"));
    g_RealCmdPipelineBarrier2 = reinterpret_cast<PFN_vkCmdPipelineBarrier2>(g_RealGetDeviceProcAddr(m_Device, "vkCmdPipelineBarrier2"));

    CheckNGX(NVSDK_NGX_VULKAN_Init_with_ProjectID(ProjectId, NVSDK_NGX_ENGINE_TYPE_CUSTOM, "1.0", L".", m_Instance, m_PhysicalDevice, m_Device,
                                                  HookGetInstanceProcAddr, HookGetDeviceProcAddr),
             "NVSDK_NGX_VULKAN_Init_with_ProjectID");
    m_NGXInitialized = true;

    NVSDK_NGX_Parameter* Capabilities = nullptr;
    CheckNGX(NVSDK_NGX_VULKAN_GetCapabilityParameters(&Capabilities), "NVSDK_NGX_VULKAN_GetCapabilityParameters");
    const char* AvailableKey = m_Opts.Feat == Feature::RayReconstruction ? NVSDK_NGX_Parameter_SuperSamplingDenoising_Available : NVSDK_NGX_Parameter_SuperSampling_Available;
    unsigned int Available = 0;
    const NVSDK_NGX_Result Result = NVSDK_NGX_Parameter_GetUI(Capabilities, AvailableKey, &Available);
    NVSDK_NGX_VULKAN_DestroyParameters(Capabilities);
    if (NVSDK_NGX_FAILED(Result) || Available == 0)
        throw Failure{std::string{"NGX reports that the feature is unavailable ("} + AvailableKey + ")"};

    CheckNGX(NVSDK_NGX_VULKAN_AllocateParameters(&m_Params), "NVSDK_NGX_VULKAN_AllocateParameters");
}

Image Repro::CreateImage(VkFormat Format, bool Output)
{
    Image Img;
    Img.Format = Format;
    Img.Output = Output;

    VkImageCreateInfo CI{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    CI.imageType = VK_IMAGE_TYPE_2D;
    CI.format = Format;
    CI.extent = {Width, Height, 1};
    CI.mipLevels = 1;
    CI.arrayLayers = 1;
    CI.samples = VK_SAMPLE_COUNT_1_BIT;
    CI.tiling = VK_IMAGE_TILING_OPTIMAL;
    CI.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | (Output ? VK_IMAGE_USAGE_STORAGE_BIT : 0);
    CI.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    Check(vkCreateImage(m_Device, &CI, nullptr, &Img.Handle), "vkCreateImage");

    VkMemoryRequirements Requirements{};
    vkGetImageMemoryRequirements(m_Device, Img.Handle, &Requirements);
    VkPhysicalDeviceMemoryProperties MemProps{};
    vkGetPhysicalDeviceMemoryProperties(m_PhysicalDevice, &MemProps);
    uint32_t TypeIndex = UINT32_MAX;
    for (uint32_t i = 0; i < MemProps.memoryTypeCount && TypeIndex == UINT32_MAX; ++i)
    {
        if ((Requirements.memoryTypeBits & (1u << i)) != 0 && (MemProps.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0)
            TypeIndex = i;
    }
    if (TypeIndex == UINT32_MAX)
        throw Failure{"No device-local memory type for an image"};
    VkMemoryAllocateInfo AllocInfo{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    AllocInfo.allocationSize = Requirements.size;
    AllocInfo.memoryTypeIndex = TypeIndex;
    Check(vkAllocateMemory(m_Device, &AllocInfo, nullptr, &Img.Memory), "vkAllocateMemory");
    Check(vkBindImageMemory(m_Device, Img.Handle, Img.Memory, 0), "vkBindImageMemory");

    VkImageViewCreateInfo ViewCI{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ViewCI.image = Img.Handle;
    ViewCI.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ViewCI.format = Format;
    ViewCI.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    Check(vkCreateImageView(m_Device, &ViewCI, nullptr, &Img.View), "vkCreateImageView");
    return Img;
}

void Repro::BeginCommands()
{
    Check(vkResetCommandBuffer(m_CommandBuffer, 0), "vkResetCommandBuffer");
    VkCommandBufferBeginInfo BeginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    BeginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    Check(vkBeginCommandBuffer(m_CommandBuffer, &BeginInfo), "vkBeginCommandBuffer");
}

void Repro::SubmitAndWait()
{
    Check(vkEndCommandBuffer(m_CommandBuffer), "vkEndCommandBuffer");
    VkSubmitInfo Submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    Submit.commandBufferCount = 1;
    Submit.pCommandBuffers = &m_CommandBuffer;
    Check(vkResetFences(m_Device, 1, &m_Fence), "vkResetFences");
    Check(vkQueueSubmit(m_Queue, 1, &Submit, m_Fence), "vkQueueSubmit");
    Check(vkWaitForFences(m_Device, 1, &m_Fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
}

void Repro::InitializeImages()
{
    m_Images.resize(ImageCount);
    m_Images[Color] = CreateImage(VK_FORMAT_R16G16B16A16_SFLOAT, false);
    m_Images[DiffuseAlbedo] = CreateImage(VK_FORMAT_R8G8B8A8_UNORM, false);
    m_Images[SpecularAlbedo] = CreateImage(VK_FORMAT_R8G8B8A8_UNORM, false);
    m_Images[Normals] = CreateImage(VK_FORMAT_R16G16B16A16_SFLOAT, false);
    m_Images[Roughness] = CreateImage(VK_FORMAT_R16_SFLOAT, false);
    m_Images[Depth] = CreateImage(VK_FORMAT_R32_SFLOAT, false);
    m_Images[Motion] = CreateImage(VK_FORMAT_R16G16_SFLOAT, false);
    m_Images[Output] = CreateImage(VK_FORMAT_R16G16B16A16_SFLOAT, true);

    const VkClearColorValue Values[ImageCount] = {
        {{0.3f, 0.2f, 0.1f, 1.0f}}, // Color
        {{0.5f, 0.5f, 0.5f, 1.0f}}, // DiffuseAlbedo
        {{0.04f, 0.04f, 0.04f, 1.0f}}, // SpecularAlbedo
        {{0.0f, 0.0f, -1.0f, 0.0f}}, // Normals
        {{0.5f, 0.0f, 0.0f, 0.0f}}, // Roughness
        {{0.5f, 0.0f, 0.0f, 0.0f}}, // Depth
        {{0.0f, 0.0f, 0.0f, 0.0f}}, // Motion
        {{0.0f, 0.0f, 0.0f, 0.0f}}, // Output
    };
    const VkImageSubresourceRange Range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    BeginCommands();
    std::vector<VkImageMemoryBarrier> Barriers;
    for (const Image& Img : m_Images)
    {
        VkImageMemoryBarrier Barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        Barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        Barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        Barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        Barrier.srcQueueFamilyIndex = Barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        Barrier.image = Img.Handle;
        Barrier.subresourceRange = Range;
        Barriers.push_back(Barrier);
    }
    vkCmdPipelineBarrier(m_CommandBuffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr,
                         static_cast<uint32_t>(Barriers.size()), Barriers.data());
    for (size_t i = 0; i < m_Images.size(); ++i)
        vkCmdClearColorImage(m_CommandBuffer, m_Images[i].Handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &Values[i], 1, &Range);
    // Inputs are read in SHADER_READ_ONLY_OPTIMAL and the output is written in GENERAL, like a typical renderer.
    for (size_t i = 0; i < m_Images.size(); ++i)
    {
        Barriers[i].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        Barriers[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | (m_Images[i].Output ? VK_ACCESS_SHADER_WRITE_BIT : 0);
        Barriers[i].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        Barriers[i].newLayout = m_Images[i].Output ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        m_Images[i].Layout = Barriers[i].newLayout;
    }
    vkCmdPipelineBarrier(m_CommandBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr,
                         static_cast<uint32_t>(Barriers.size()), Barriers.data());
    SubmitAndWait();

    // Identity view, simple perspective projection (row-major, row vectors).
    const float Near = 0.1f;
    const float Far = 1000.0f;
    const float YScale = 1.7320508f; // 1 / tan(30 degrees)
    const float XScale = YScale * Height / Width;
    for (int i = 0; i < 4; ++i)
        m_WorldToView[i * 5] = 1.0f;
    m_ViewToClip[0] = XScale;
    m_ViewToClip[5] = YScale;
    m_ViewToClip[10] = Far / (Far - Near);
    m_ViewToClip[11] = 1.0f;
    m_ViewToClip[14] = -Near * Far / (Far - Near);
}

NVSDK_NGX_Resource_VK Repro::Resource(const Image& Img) const
{
    return NVSDK_NGX_Create_ImageView_Resource_VK(Img.View, Img.Handle, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, Img.Format, Width, Height, Img.Output);
}

void Repro::CreateFeature()
{
    SetPhase("feature creation");
    BeginCommands();
    NVSDK_NGX_Result Result = NVSDK_NGX_Result_Fail;
    if (m_Opts.Feat == Feature::RayReconstruction)
    {
        NVSDK_NGX_DLSSD_Create_Params Create{};
        Create.InDenoiseMode = NVSDK_NGX_DLSS_Denoise_Mode_DLUnified;
        Create.InRoughnessMode = NVSDK_NGX_DLSS_Roughness_Mode_Unpacked;
        Create.InUseHWDepth = NVSDK_NGX_DLSS_Depth_Type_HW;
        Create.InWidth = Create.InTargetWidth = Width;
        Create.InHeight = Create.InTargetHeight = Height;
        Create.InPerfQualityValue = NVSDK_NGX_PerfQuality_Value_DLAA;
        Create.InFeatureCreateFlags = NVSDK_NGX_DLSS_Feature_Flags_MVLowRes;
        Result = NGX_VULKAN_CREATE_DLSSD_EXT1(m_Device, m_CommandBuffer, 1, 1, &m_Feature, m_Params, &Create);
    }
    else
    {
        NVSDK_NGX_DLSS_Create_Params Create{};
        Create.Feature.InWidth = Create.Feature.InTargetWidth = Width;
        Create.Feature.InHeight = Create.Feature.InTargetHeight = Height;
        Create.Feature.InPerfQualityValue = NVSDK_NGX_PerfQuality_Value_DLAA;
        Create.InFeatureCreateFlags = NVSDK_NGX_DLSS_Feature_Flags_MVLowRes;
        Result = NGX_VULKAN_CREATE_DLSS_EXT1(m_Device, m_CommandBuffer, 1, 1, &m_Feature, m_Params, &Create);
    }
    CheckNGX(Result, "NGX feature creation");
    SubmitAndWait();
}

void Repro::Evaluate(uint32_t Frame)
{
    SetPhase("frame " + std::to_string(Frame));
    NVSDK_NGX_Resource_VK Res[ImageCount];
    for (size_t i = 0; i < ImageCount; ++i)
        Res[i] = Resource(m_Images[i]);

    BeginCommands();
    NVSDK_NGX_Result Result = NVSDK_NGX_Result_Fail;
    if (m_Opts.Feat == Feature::RayReconstruction)
    {
        NVSDK_NGX_VK_DLSSD_Eval_Params Eval{};
        Eval.pInColor = &Res[Color];
        Eval.pInOutput = &Res[Output];
        Eval.pInDiffuseAlbedo = &Res[DiffuseAlbedo];
        Eval.pInSpecularAlbedo = &Res[SpecularAlbedo];
        Eval.pInNormals = &Res[Normals];
        Eval.pInRoughness = &Res[Roughness];
        Eval.pInDepth = &Res[Depth];
        Eval.pInMotionVectors = &Res[Motion];
        Eval.InRenderSubrectDimensions = {Width, Height};
        Eval.InReset = Frame == 0 ? 1 : 0;
        Eval.InMVScaleX = Eval.InMVScaleY = 1.0f;
        Eval.InPreExposure = Eval.InExposureScale = 1.0f;
        Eval.pInWorldToViewMatrix = m_WorldToView;
        Eval.pInViewToClipMatrix = m_ViewToClip;
        Result = NGX_VULKAN_EVALUATE_DLSSD_EXT(m_CommandBuffer, m_Feature, m_Params, &Eval);
    }
    else
    {
        NVSDK_NGX_VK_DLSS_Eval_Params Eval{};
        Eval.Feature.pInColor = &Res[Color];
        Eval.Feature.pInOutput = &Res[Output];
        Eval.pInDepth = &Res[Depth];
        Eval.pInMotionVectors = &Res[Motion];
        Eval.InRenderSubrectDimensions = {Width, Height};
        Eval.InReset = Frame == 0 ? 1 : 0;
        Eval.InMVScaleX = Eval.InMVScaleY = 1.0f;
        Eval.InPreExposure = Eval.InExposureScale = 1.0f;
        Result = NGX_VULKAN_EVALUATE_DLSS_EXT(m_CommandBuffer, m_Feature, m_Params, &Eval);
    }
    CheckNGX(Result, "NGX feature evaluation");
    SubmitAndWait();
}

void Repro::Destroy()
{
    if (m_Device != VK_NULL_HANDLE)
        vkDeviceWaitIdle(m_Device);
    if (m_Feature != nullptr)
        NVSDK_NGX_VULKAN_ReleaseFeature(m_Feature);
    m_Feature = nullptr;
    if (m_Params != nullptr)
        NVSDK_NGX_VULKAN_DestroyParameters(m_Params);
    m_Params = nullptr;
    if (m_NGXInitialized)
        NVSDK_NGX_VULKAN_Shutdown1(m_Device);
    m_NGXInitialized = false;
    for (Image& Img : m_Images)
    {
        vkDestroyImageView(m_Device, Img.View, nullptr);
        vkDestroyImage(m_Device, Img.Handle, nullptr);
        vkFreeMemory(m_Device, Img.Memory, nullptr);
    }
    m_Images.clear();
    if (m_Device != VK_NULL_HANDLE)
    {
        vkDestroyFence(m_Device, m_Fence, nullptr);
        vkDestroyCommandPool(m_Device, m_CommandPool, nullptr);
        vkDestroyDevice(m_Device, nullptr);
        m_Device = VK_NULL_HANDLE;
    }
    if (m_Messenger != VK_NULL_HANDLE)
    {
        auto DestroyMessenger = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(vkGetInstanceProcAddr(m_Instance, "vkDestroyDebugUtilsMessengerEXT"));
        DestroyMessenger(m_Instance, m_Messenger, nullptr);
        m_Messenger = VK_NULL_HANDLE;
    }
    if (m_Instance != VK_NULL_HANDLE)
        vkDestroyInstance(m_Instance, nullptr);
    m_Instance = VK_NULL_HANDLE;
}

int Repro::Run()
{
    CreateInstance();
    if (m_Opts.ListAdapters)
    {
        SelectPhysicalDevice();
        return ExitCorrect;
    }
    CreateDevice();
    InitNGX();
    InitializeImages();
    CreateFeature();
    PrintLoadedNGXModules();
    for (uint32_t Frame = 0; Frame < m_Opts.Frames; ++Frame)
        Evaluate(Frame);
    SetPhase("teardown");

    const char* FeatureName = m_Opts.Feat == Feature::RayReconstruction ? "rr (DLSS Ray Reconstruction)" : "sr (DLSS Super Resolution)";
    std::printf("Feature=%s, %ux%u, frames=%u, validation layer=%s\n", FeatureName, Width, Height, m_Opts.Frames, m_ValidationEnabled ? "on" : "off");
    std::printf("NGX created %zu images and recorded %zu image barriers on them.\n", g_Tracker.CreatedImages, g_Tracker.Barriers);

    for (const LayoutFinding& F : g_Tracker.Findings)
    {
        std::printf("WRONG OLD LAYOUT (%s): image 0x%016llX '%s' (format %d, %ux%u, created during %s) is in %s, NGX barrier declares old layout %s -> new layout %s\n",
                    F.Phase.c_str(), static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(F.Image)), F.Name.c_str(), static_cast<int>(F.Format),
                    F.Extent.width, F.Extent.height, F.CreatedIn.c_str(), LayoutName(F.ActualLayout), LayoutName(F.DeclaredOldLayout), LayoutName(F.NewLayout));
    }

    size_t NGXValidationErrors = 0;
    size_t OtherValidationErrors = 0;
    {
        std::lock_guard<std::mutex> Lock{g_ValidationMutex};
        for (const ValidationMessage& Msg : g_ValidationErrors)
        {
            std::printf("VALIDATION ERROR (%s, %s object): %s\n  %s\n", Msg.Phase.c_str(), Msg.InvolvesNGXObject ? "NGX" : "application", Msg.Id.c_str(), Msg.Text.c_str());
            (Msg.InvolvesNGXObject ? NGXValidationErrors : OtherValidationErrors)++;
        }
    }
    if (OtherValidationErrors > 0)
    {
        std::printf("ERROR: %zu validation errors on application objects; the repro itself is invalid.\n", OtherValidationErrors);
        return ExitError;
    }
    if (!g_Tracker.Findings.empty() || NGXValidationErrors > 0)
    {
        std::printf("WRONG_LAYOUT: %zu NGX images with a wrong declared old layout, %zu validation errors on NGX objects\n", g_Tracker.Findings.size(), NGXValidationErrors);
        return ExitWrongLayout;
    }
    std::printf("CORRECT: every NGX image barrier declared the layout its image was in; no validation errors\n");
    return ExitCorrect;
}

} // namespace

int main(int argc, char** argv)
{
    Options Opts;
    if (!ParseOptions(argc, argv, Opts))
    {
        PrintUsage();
        return ExitError;
    }
    if (Opts.Help)
    {
        PrintUsage();
        return ExitCorrect;
    }
    try
    {
        Repro R{Opts};
        return R.Run();
    }
    catch (const std::exception& Error)
    {
        std::printf("ERROR: %s\n", Error.what());
        return ExitError;
    }
}
