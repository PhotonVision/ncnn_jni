# Building On a Rubik Pi

```
sudo apt-get update
sudo apt-get install -y build-essential cmake openjdk-25-jdk default-jdk
git clone https://github.com/PhotonVision/ncnn_jni
cmake -B cmake_build -S . -DCMAKE_BUILD_TYPE=Debug -DCMAKE_INSTALL_PREFIX=cmake_build -DOPENCV_ARCH=linuxx86-64 ;
cmake --build cmake_build --target install -- -j 4
# Sudo is needed because of some weird permission issues with gradle and native libraries
sudo ./gradlew build -x spotlessCheck
```

## Local PhotonVision development

Publish platform-specific JNI artifacts to `~/.m2` so PhotonVision can consume them with `mavenLocal()`:

```bash
# linuxx86-64 host
cmake -B cmake_build -S . -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=cmake_build -DOPENCV_ARCH=linuxx86-64
cmake --build cmake_build --target install -- -j"$(nproc)"
./gradlew publishToMavenLocal -PncnnLocalVersion=dev-local -PArchOverride=linuxx86-64

# linuxarm64 host (or cross with aarch64-toolchain.cmake)
cmake -B cmake_build -S . -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=cmake_build -DOPENCV_ARCH=linuxarm64 \
  -DCMAKE_TOOLCHAIN_FILE=aarch64-toolchain.cmake
cmake --build cmake_build --target install -- -j"$(nproc)"
./gradlew publishToMavenLocal -PncnnLocalVersion=dev-local -PArchOverride=linuxarm64
```

PhotonVision should then depend on `org.photonvision:ncnn_jni-java:dev-local` and
`org.photonvision:ncnn_jni-jni:dev-local:<platform>` where `<platform>` is
`linuxx86-64` or `linuxarm64`.

## MemLeak test

Build and run repeated iterations of creating and destroying a detector to find memory leaks. It's necessary to watch memory by hand, as the test only runs repeated create and destroy cycles, it doesn't monitor memory.

```
./gradlew build -PmemLeakTestIterations=1000
```

## Benchmark

Run the detect function repeatedly to benchmark performance.

```
./gradlew build -PbenchmarkIterations=1000
```
