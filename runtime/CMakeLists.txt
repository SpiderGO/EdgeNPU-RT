add_library(tinynpu_runtime 
                src/device.cpp 
                src/gemm.cpp 
                src/command.cpp
                src/cpu_backend.cpp
                src/fpga_backend.cpp)

target_include_directories(tinynpu_runtime PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(tinynpu_runtime PUBLIC ../driver/uapi)

if(EDGE_NPU_BUILD_FPGA_MMIO)
    add_library(tinynpu_mmio STATIC src/tinynpu_mmio.c)
    target_include_directories(tinynpu_mmio PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
    )
endif()