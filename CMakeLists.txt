cmake_minimum_required(VERSION 3.20)
project(haven_voice VERSION 2.0.0 LANGUAGES CXX)

include(GNUInstallDirs)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(HAVEN_VOICE_ENABLE_AVX2 "Enable x86_64 AVX2/FMA SIMD kernels" ON)
option(HAVEN_VOICE_BUILD_TESTS "Build unit and synthesis verification tests" ON)
option(HAVEN_VOICE_STATIC_RUNTIME "Statically link C/C++ runtime where supported" ON)

if(MSVC)
    add_compile_options(/W4 /O2 /utf-8)
    if(HAVEN_VOICE_ENABLE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
        add_compile_options(/arch:AVX2)
    endif()
    add_compile_definitions(NOMINMAX _CRT_SECURE_NO_WARNINGS)
else()
    add_compile_options(-Wall -Wextra -Wpedantic -O3)
    if(HAVEN_VOICE_ENABLE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
        add_compile_options(-mavx2 -mfma)
    endif()
    if(WIN32)
        add_compile_definitions(NOMINMAX)
    endif()
    if(HAVEN_VOICE_STATIC_RUNTIME AND NOT APPLE)
        add_link_options(-static-libgcc -static-libstdc++ -static)
    endif()
endif()

add_compile_definitions(HAVEN_VOICE_VERSION="${PROJECT_VERSION}")

add_library(haven_voice_core STATIC
    src/cmudict.cpp
    src/cmudict_data.cpp
    src/g2p.cpp
    src/voice_bank.cpp
    src/audio_dsp.cpp
    src/safetensors.cpp
    src/ort_session.cpp
    src/phonon_engine.cpp
    src/piper_engine.cpp
    src/voice_engine.cpp
)

target_include_directories(haven_voice_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

if(NOT WIN32)
    find_package(Threads REQUIRED)
    target_link_libraries(haven_voice_core PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
endif()

add_executable(haven-voice-cli src/cli_main.cpp)
target_link_libraries(haven-voice-cli PRIVATE haven_voice_core)

add_executable(haven-voice-server src/server_main.cpp)
target_link_libraries(haven-voice-server PRIVATE haven_voice_core)
if(WIN32)
    target_link_libraries(haven-voice-server PRIVATE ws2_32)
endif()

install(TARGETS haven-voice-cli haven-voice-server
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

if(HAVEN_VOICE_BUILD_TESTS)
    enable_testing()
    add_executable(haven_voice_tests tests/test_main.cpp)
    target_link_libraries(haven_voice_tests PRIVATE haven_voice_core)
    add_test(NAME haven_voice_core_tests COMMAND haven_voice_tests)
endif()
