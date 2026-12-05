# SPDX-License-Identifier: Apache-2.0

# QSA's sparse GQA attention op, part of libttiom; so far its host partition only.
target_sources(libttiom
    PRIVATE
        partition.cpp
        partition.hpp
)
