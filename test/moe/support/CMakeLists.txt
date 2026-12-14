# SPDX-License-Identifier: Apache-2.0

# MOE's test kit (002-ENGINE/MOE/DEVICE): a MoeStep from a GgufSet at the caller's MoeShape,
# DeepSeek's LayerStack opened on it, the uniform Usage Profile writer, and MoeStep's hook phases called directly at
# any MoeShape (direct_call.hpp: moe_direct), for moe_device and the model campaigns.
# Its headers include public headers only; src/dense/testing.hpp stays private.
add_library(ttiom_moe_testkit STATIC
        direct_call.cpp
        direct_call.hpp
        moe_stack.cpp
        moe_stack.hpp
)

target_include_directories(ttiom_moe_testkit
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
    PRIVATE
        ${PROJECT_SOURCE_DIR}/src
)

# ttiom_deepseek_test_support: RefMoeHook (LayerForwardHook), and device(), the alloc and transients checks for users;
# ttiom_devexp_testkit: float_to_bf16 for the direct calls' device x.
target_link_libraries(ttiom_moe_testkit
    PUBLIC
        libttiom
        ttiom_deepseek_test_support
    PRIVATE
        ttiom_devexp_testkit
)

# placement_test.hpp's ProfileFile (write_uniform_profile); its scratch_dir() is not used.
# TTIOM_SOURCE_DIR: fallback path for data/usage-profile/usage-profile.shipped.
target_compile_definitions(ttiom_moe_testkit
    PRIVATE
        TTIOM_PLACEMENT_SCRATCH="${CMAKE_CURRENT_BINARY_DIR}/scratch"
        TTIOM_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
)
