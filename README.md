# NVIDIA DLSS Ray Reconstruction Vulkan image layout repro

A standalone, offscreen reproduction of **DLSS Ray Reconstruction (DLSS-RR)** on Vulkan recording a pipeline barrier
with a wrong old layout for two of its own internal images. NGX creates the images with
`initialLayout = VK_IMAGE_LAYOUT_UNDEFINED` when the feature is created and never transitions them out of it. The first
barrier it records on them, during the first evaluation, declares `oldLayout = VK_IMAGE_LAYOUT_GENERAL`. The Khronos
validation layer reports this at submission. DLSS Super Resolution, run through the same application code, records
correct transitions.

The images are created and used only by NGX, so an application cannot transition them itself.

The application uses only C++17, the Vulkan SDK and the official
[NVIDIA DLSS SDK](https://github.com/NVIDIA/DLSS) 310.9.16. There is no window, swapchain, engine or threading. CMake
downloads only the DLSS SDK files the program needs, from tag `v310.9.16` (commit
`9981c6350dc58c0ce21f024fd65e31e851c31689`). Each file is checked against a pinned SHA-256: the headers, the NGX loader
library, `nvngx_dlss.dll` and `nvngx_dlssd.dll`. This is about 115 MB instead of the whole repository.

## Build and run

Requirements:

- Windows x64.
- CMake 3.20+.
- Visual Studio 2022 with **Desktop development with C++**.
- The [Vulkan SDK](https://vulkan.lunarg.com/), which provides the headers, the loader library and
  `VK_LAYER_KHRONOS_validation`.
- An NVIDIA RTX GPU.

From this directory in PowerShell:

```powershell
cmake -S . -B build -A x64
cmake --build build --config Release --parallel
.\build\Release\vk_rr_layout_repro.exe --list-adapters
cmake --build build --config Release --target repro
```

The `repro` target runs two **separate processes**: DLSS Super Resolution as a control, then DLSS-RR. By default the
first NVIDIA GPU is used. To select another Vulkan physical device, or to change the number of evaluations:

```powershell
cmake -S . -B build -DREPRO_ADAPTER=1
cmake -S . -B build -DREPRO_FRAMES=16
cmake --build build --config Release --target repro
```

The runner reports `REPRODUCED` when the control is correct and DLSS-RR declares a wrong layout. It reports
`NOT REPRODUCED` when both are correct. Either result means the experiment completed successfully. Setup/API failures,
an unsupported GPU, timeouts, or a failing control make the runner fail.

## Minimal reproduction

```powershell
.\build\Release\vk_rr_layout_repro.exe --feature rr
$LASTEXITCODE
```

This returns **1** on the affected setup. Other cases:

```powershell
# Control: DLSS Super Resolution with the same device, inputs and submission pattern.
.\build\Release\vk_rr_layout_repro.exe --feature sr

# DLSS-RR without the validation layer: the barrier tracker alone detects the problem.
.\build\Release\vk_rr_layout_repro.exe --feature rr --no-validation
```

Executable exit codes:

| Code | Meaning |
| --- | --- |
| 0 | Every barrier NGX recorded on its images declared the layout the image was in, and there were no validation errors |
| 1 | NGX declared a wrong old layout for one of its images, or the validation layer reported an error on an NGX object |
| 2 | Argument, Vulkan or NGX failure, unsupported GPU or feature, or a validation error on an application object |

## What the program does

1. **Instance.** Creates a Vulkan 1.3 instance with the instance extensions NGX requires for the selected feature,
   plus `VK_EXT_debug_utils` and, when installed, `VK_LAYER_KHRONOS_validation`.
2. **Device.** Creates a device on the first NVIDIA GPU with one graphics and compute queue, the device extensions NGX
   requires, and `bufferDeviceAddress`.
3. **NGX initialization.** Calls `NVSDK_NGX_VULKAN_Init_with_ProjectID` with wrapped `vkGetInstanceProcAddr` and
   `vkGetDeviceProcAddr`. The wrappers forward everything to the loader, but intercept these calls to record every
   image NGX creates (with its initial layout and debug name) and every image barrier NGX records:
   - `vkCreateImage`, `vkDestroyImage`
   - `vkSetDebugUtilsObjectNameEXT`
   - `vkCmdPipelineBarrier`, `vkCmdPipelineBarrier2`
4. **Inputs.** Creates the 640x360 inputs (color, albedos, normals, roughness, depth, motion vectors) and an output.
   It clears them and transitions them correctly: inputs to `SHADER_READ_ONLY_OPTIMAL`, the output to `GENERAL`.
5. **Feature creation.** Creates the feature in DLAA mode (`NGX_VULKAN_CREATE_DLSSD_EXT1` or
   `NGX_VULKAN_CREATE_DLSS_EXT1`), recording into a command buffer, then submits it and waits.
6. **Evaluation.** Evaluates the feature `--frames` times, resetting history on the first frame. Each evaluation is
   recorded into its own command buffer, which is submitted and waited for before the next one is recorded.
7. **Check.** Because of this, recording order equals execution order. For every barrier on an NGX image, the tracker
   checks that `oldLayout` is `UNDEFINED` or the layout the image is currently in, and then applies `newLayout`.

The application never touches NGX's internal images. Only the feature, DLSS-RR or DLSS Super Resolution, changes.

## Observed results

Validated on 2026-12-28:

- Windows 11 build 26300, MSVC 19.44.35230.
- Vulkan SDK 1.4.350.0, with the validation layer from that SDK.
- NVIDIA GeForce RTX 5060, driver 621.47, Vulkan 1.4.357.
- DLSS SDK 310.9.16: `nvngx_dlss.dll` and `nvngx_dlssd.dll` 310.9.16.0, loaded from the executable directory.

| Experiment | NGX images | Barriers on them (4 frames) | Wrong old layouts | Validation errors on NGX objects |
| --- | --- | --- | --- | --- |
| DLSS Super Resolution | 6 | 5 | 0 | 0 |
| DLSS Ray Reconstruction | 14 | 196 | **2** | **2** |
| DLSS Ray Reconstruction, `--no-validation` | 14 | 196 | **2** | (layer off) |

The same 2 images are affected with `--frames 16`. Later frames are correct, because their barriers are
`GENERAL -> GENERAL` and the image is in `GENERAL` by then.

Affected output (the long validation message is abbreviated):

```text
Feature=rr (DLSS Ray Reconstruction), 640x360, frames=4, validation layer=on
NGX created 14 images and recorded 196 image barriers on them.
WRONG OLD LAYOUT (frame 0): image 0x00011B000000011B 'nv.ngx.dlssd.resource' (format 83, 640x360, created during feature creation) is in UNDEFINED, NGX barrier declares old layout GENERAL -> new layout GENERAL
WRONG OLD LAYOUT (frame 0): image 0x00011E000000011E 'nv.ngx.dlssd.resource' (format 83, 640x360, created during feature creation) is in UNDEFINED, NGX barrier declares old layout GENERAL -> new layout GENERAL
VALIDATION ERROR (frame 0, NGX object): VUID-vkCmdDraw-None-09600
  vkQueueSubmit(): pSubmits[0] command buffer VkCommandBuffer 0x21825a3e0d0 expects VkImage 0x11b000000011b[nv.ngx.dlssd.resource] (subresource: aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, mipLevel = 0, arrayLayer = 0) to be in layout VK_IMAGE_LAYOUT_GENERAL--instead, current layout is VK_IMAGE_LAYOUT_UNDEFINED.
  ...
WRONG_LAYOUT: 2 NGX images with a wrong declared old layout, 2 validation errors on NGX objects
```

Format 83 is `VK_FORMAT_R16G16_SFLOAT`. The images have the input resolution, and usage
`TRANSFER_SRC | TRANSFER_DST | SAMPLED | STORAGE`.

NGX records no draw calls: DLSS-RR runs as `vkCmdCuLaunchKernelNVX` kernels. The validation layer still reports the
mismatch under the `vkCmdDraw` VUID at submission.

The other 12 DLSS-RR images get a correct `UNDEFINED -> GENERAL` transition first. The 2 affected images skip it.

Consequences:

- Transitioning from `GENERAL` while the image is in `UNDEFINED` is invalid usage, and the contents of the image are
  undefined.
- On the first frame, with history reset, this has no visible effect on the tested GPU.
- Applications that treat validation errors as failures cannot avoid this one: the images are internal to NGX.

The result isolates a problem in DLSS-RR's Vulkan path on this setup. It does not establish whether the snippet or the
NGX core is responsible, or which other GPUs, drivers and DLSS versions are affected.

Originally found through DiligentCore's `RayReconstructionTest.EvaluateAndReadback` in Vulkan mode. That test runs
DLSS-RR with the validation layer and treats validation errors as failures. Application-side handling
([DiligentCore commit](https://github.com/hzqst/DiligentCore/commit/138ac7742586155a5571e43643035ebc544d7b82)): the test ignores
exactly this message, the VUID combined with the `nv.ngx.dlssd.resource` object and the `GENERAL`/`UNDEFINED` layout
pair, while all other validation errors still fail it.
