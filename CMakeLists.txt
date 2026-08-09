cmake_minimum_required(VERSION 3.24)

project(ncnn_jni LANGUAGES CXX)

set(CMAKE_POLICY_VERSION_MINIMUM 3.5)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)
set(CMAKE_BUILD_RPATH "$ORIGIN;$ORIGIN/../lib")
set(CMAKE_INSTALL_RPATH "$ORIGIN")

set(BUILD_SHARED_LIBS OFF)

if(DEFINED ENV{JAVA_HOME})
    if(EXISTS "$ENV{JAVA_HOME}/include/jni.h")
        list(APPEND JNI_SEARCH_PATHS "$ENV{JAVA_HOME}/include")
    elseif(EXISTS "$ENV{JAVA_HOME}/lib/openjdk/include/jni.h")
        list(APPEND JNI_SEARCH_PATHS "$ENV{JAVA_HOME}/lib/openjdk/include")
    endif()
endif()

find_path(JNI_INCLUDE_DIR NAMES jni.h PATHS ${JNI_SEARCH_PATHS})

find_path(
    JNI_MD_INCLUDE_DIR
    NAMES jni_md.h
    PATHS ${JNI_SEARCH_PATHS}
    PATH_SUFFIXES linux darwin win32
)

if(NOT JNI_INCLUDE_DIR OR NOT JNI_MD_INCLUDE_DIR)
    message(
        FATAL_ERROR
        "Could not locate JNI headers. Set JAVA_HOME to a JDK installation."
    )
endif()

find_package(Threads REQUIRED)

set(OPENCV_VERSION "2027-4.13.0-3")
# also valid: windowsx86-64

# type can be "", "debug", "static", or "staticdebug"
set(OPENCV_TYPE "")

include(FetchContent)
FetchContent_Declare(
    opencv_lib
    URL
        https://frcmaven.wpi.edu/artifactory/release/org/wpilib/thirdparty/opencv/opencv-cpp/${OPENCV_VERSION}/opencv-cpp-${OPENCV_VERSION}-${OPENCV_ARCH}${OPENCV_TYPE}.zip
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(opencv_lib)

FetchContent_Declare(
    opencv_header
    URL
        https://frcmaven.wpi.edu/artifactory/release/org/wpilib/thirdparty/opencv/opencv-cpp/${OPENCV_VERSION}/opencv-cpp-${OPENCV_VERSION}-headers.zip
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(opencv_header)

file(
    GLOB_RECURSE OPENCV_LIB_PATH
    "${opencv_lib_SOURCE_DIR}/**/*.lib"
    "${opencv_lib_SOURCE_DIR}/**/*.so*"
)

set(OPENCV_INCLUDE_PATH ${opencv_header_SOURCE_DIR})
message("Depending on opencv ${OPENCV_LIB_PATH}")

include(GNUInstallDirs)

set(NCNN_COMMIT_HASH "8c18666821ebdcab666e1d4127f153aa45263bbc")

# Configure NCNN build options before fetching
set(NCNN_BUILD_EXAMPLES OFF CACHE BOOL "build examples" FORCE)
set(NCNN_BUILD_TOOLS OFF CACHE BOOL "build tools" FORCE)
set(NCNN_BUILD_TESTS OFF CACHE BOOL "build tests" FORCE)
set(NCNN_SHARED_LIB OFF CACHE BOOL "build shared library" FORCE)
# TODO: VULKAN MAYBE?
set(NCNN_VULKAN OFF CACHE BOOL "build with vulkan compute support" FORCE)
set(NCNN_INT8 ON CACHE BOOL "build with int8 support" FORCE)
set(NCNN_BF16 ON CACHE BOOL "build with bf16 support" FORCE)

FetchContent_Declare(
    ncnn
    GIT_REPOSITORY https://github.com/Tencent/ncnn.git
    GIT_TAG        ${NCNN_COMMIT_HASH}
    GIT_PROGRESS   TRUE
    GIT_SUBMODULES_RECURSE TRUE
)
FetchContent_MakeAvailable(ncnn)

file(GLOB NATIVE_SOURCES CONFIGURE_DEPENDS src/main/native/cpp/*.cpp)

add_library(${PROJECT_NAME} SHARED ${NATIVE_SOURCES})

target_include_directories(
    ${PROJECT_NAME}
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${OPENCV_INCLUDE_PATH}
        ${JNI_INCLUDE_DIR}
        ${JNI_MD_INCLUDE_DIR}
)

target_link_libraries(
    ${PROJECT_NAME}
    PRIVATE
        Threads::Threads
        ${OPENCV_LIB_PATH}
        ncnn
        ${CMAKE_DL_LIBS}
)

install(TARGETS ${PROJECT_NAME})
