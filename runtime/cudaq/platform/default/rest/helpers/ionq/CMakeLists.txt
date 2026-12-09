# ============================================================================ #
# Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                   #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
add_library(cudaq-serverhelper-ionq SHARED IonQServerHelper.cpp )
target_link_libraries(cudaq-serverhelper-ionq
  PUBLIC 
    cudaq-common 
    cudaq-logger 
)
install(TARGETS cudaq-serverhelper-ionq DESTINATION lib
        COMPONENT Runtime)

