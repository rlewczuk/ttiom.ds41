# SPDX-License-Identifier: Apache-2.0

# The Expert Cache and its Promotion pipeline (002-ENGINE/CACHE), part of libttiom. It uses
# only the header types of ttiom_placement.
target_sources(libttiom
    PRIVATE
        device_slot_writer.cpp
        device_slot_writer.hpp
        expert_cache.cpp
        expert_table.cpp
        expert_table.hpp
        mxfp4_coded.cpp
        mxfp4_coded.hpp
        mxfp4_coded_avx512.cpp
        pipeline.cpp
        pipeline.hpp
        reader_expert_reader.cpp
        residency.cpp
        residency.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/cache/expert_cache.hpp
        ${PROJECT_SOURCE_DIR}/include/ttiom/cache/slot_writer.hpp
)

# Only the AVX-512 converter TU gets ISA flags; runtime dispatch via host::detail::cpu_features()
# keeps baseline builds and valgrind safe. Registered in ttiom_host_isa_sources so
# host_isa_static_init verifies zero dynamic initializers.
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/mxfp4_coded_avx512.cpp
    TARGET_DIRECTORY libttiom
    PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl"
)
set_property(GLOBAL APPEND PROPERTY ttiom_host_isa_sources
    ${CMAKE_CURRENT_SOURCE_DIR}/mxfp4_coded_avx512.cpp
)
