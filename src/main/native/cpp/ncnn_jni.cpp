/*
 * Copyright (C) Photon Vision.
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#include "ncnn_jni.hpp"

#include "ncnn_model.hpp"
#include "ncnn_model_data.hpp"

// the functions for JNI Load/Unload and creating jni objects are copied from
// tflite_jni

// JNI global variables for class references and method IDs
static jclass detectionResultClass = nullptr;
static jclass runtimeExceptionClass = nullptr;
static jmethodID detectionResultConstructor = nullptr;

// Called automatically when the library is loaded via System.loadLibrary()
JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void* reserved)
{
    JNIEnv* env;
    if (vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) != JNI_OK)
    {
        return JNI_ERR;
    }

    // Cache exception classes
    jclass localRuntimeClass = env->FindClass("java/lang/RuntimeException");
    if (localRuntimeClass)
    {
        runtimeExceptionClass = (jclass)env->NewGlobalRef(localRuntimeClass);
        env->DeleteLocalRef(localRuntimeClass);
    }

    // Find the detection result class
    jclass localClass =
        env->FindClass("org/photonvision/ncnn/NcnnJNI$NcnnResult");
    if (!localClass)
    {
        std::printf(
            "Couldn't find class "
            "org/photonvision/ncnn/NcnnJNI$NcnnResult!\n");
        return JNI_ERR;
    }

    // Create global reference
    detectionResultClass = (jclass)env->NewGlobalRef(localClass);
    env->DeleteLocalRef(localClass);

    if (!detectionResultClass)
    {
        std::printf("Couldn't create global reference to class!\n");
        return JNI_ERR;
    }

    detectionResultConstructor =
        env->GetMethodID(detectionResultClass, "<init>", "(IIIIFIF)V");
    if (!detectionResultConstructor)
    {
        std::printf("ERROR: Could not find constructor for NcnnResult!\n");
        return JNI_ERR;
    }

    return JNI_VERSION_1_6;
}

static jobject MakeJObject(JNIEnv* env, const DetectionResult& result)
{
    if (!detectionResultClass || !detectionResultConstructor)
    {
        std::printf("ERROR: could not find detection result constructor!\n");
        return nullptr;
    }

    return env->NewObject(detectionResultClass, detectionResultConstructor,
                          result.bbox.x1, result.bbox.y1, result.bbox.x2,
                          result.bbox.y2, result.prob, result.label,
                          0.0f); // todo: angle?
}

// Helper function to throw exceptions
static void ThrowRuntimeException(JNIEnv* env, const char* message)
{
    if (runtimeExceptionClass)
    {
        env->ThrowNew(runtimeExceptionClass, message);
    }
}

// Called automatically when the class loader containing the native library is
// garbage collected
JNIEXPORT void JNICALL JNI_OnUnload(JavaVM* vm, void* reserved)
{
    JNIEnv* env;
    if (vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) == JNI_OK)
    {
        if (detectionResultClass)
        {
            env->DeleteGlobalRef(detectionResultClass);
            detectionResultClass = nullptr;
        }
        if (runtimeExceptionClass)
        {
            env->DeleteGlobalRef(runtimeExceptionClass);
            runtimeExceptionClass = nullptr;
        }
    }
}

/*
 * Class:     org_photonvision_ncnn_NcnnJNI
 * Method:    create
 * Signature: (Ljava/lang/String;Ljava/lang/String;III)J
 */
JNIEXPORT jlong JNICALL
Java_org_photonvision_ncnn_NcnnJNI_create
(JNIEnv* env, jclass clazz, jstring binPath, jstring paramPath,
 jint inputSize, jint version, jint source)
{
    (void)clazz;
    (void)version;
    (void)source;

    if (!binPath || !paramPath)
    {
        ThrowRuntimeException(env, "Model paths must not be null");
        return 0;
    }

    const char* bin_path = env->GetStringUTFChars(binPath, nullptr);
    const char* param_path = env->GetStringUTFChars(paramPath, nullptr);

    if (!bin_path || !param_path)
    {
        if (bin_path)
        {
            env->ReleaseStringUTFChars(binPath, bin_path);
        }
        if (param_path)
        {
            env->ReleaseStringUTFChars(paramPath, param_path);
        }
        ThrowRuntimeException(env, "Failed to read model paths");
        return 0;
    }

    NcnnModelData* model_data =
        create_ncnn_model(bin_path, param_path, inputSize);

    env->ReleaseStringUTFChars(binPath, bin_path);
    env->ReleaseStringUTFChars(paramPath, param_path);

    if (!model_data)
    {
        ThrowRuntimeException(env, "Failed to create model!");
        return 0;
    }

    return reinterpret_cast<jlong>(model_data);
}

/*
 * Class:     org_photonvision_ncnn_NcnnJNI
 * Method:    destroy
 * Signature: (J)V
 */
JNIEXPORT void JNICALL
Java_org_photonvision_ncnn_NcnnJNI_destroy
(JNIEnv* env, jclass clazz, jlong ptr)
{
    (void)clazz;

    auto* model_data = reinterpret_cast<NcnnModelData*>(ptr);

    if (!model_data)
    {
        ThrowRuntimeException(env, "Invalid model ptr!");
        return;
    }

    destroy_ncnn_model(model_data);
}

/*
 * Class:     org_photonvision_ncnn_NcnnJNI
 * Method:    detect
 * Signature: (JJDD)[Ljava/lang/Object;
 */
JNIEXPORT jobjectArray JNICALL
Java_org_photonvision_ncnn_NcnnJNI_detect
(JNIEnv* env, jclass clazz, jlong detectorPtr, jlong imagePtr,
 jdouble boxThresh, jdouble nmsThreshold)
{
    (void)clazz;

    auto* model_data = reinterpret_cast<NcnnModelData*>(detectorPtr);
    auto* img = reinterpret_cast<cv::Mat*>(imagePtr);

    if (!model_data)
    {
        ThrowRuntimeException(env, "Invalid model ptr!");
        return nullptr;
    }

    if (!img || img->empty())
    {
        ThrowRuntimeException(env, "Invalid image!");
        return nullptr;
    }

    std::vector<DetectionResult> result;

    try
    {
        result =
            detect_ncnn_model(model_data, *img, static_cast<float>(nmsThreshold),
                              static_cast<float>(boxThresh));
    }
    catch (const std::exception& e)
    {
        ThrowRuntimeException(env, e.what());
        return nullptr;
    }

    int res_size = static_cast<int>(result.size());

    jobjectArray resultArr =
        env->NewObjectArray(res_size, detectionResultClass, nullptr);

    if (!resultArr)
    {
        ThrowRuntimeException(env, "Couldn't create result array!");
        return nullptr;
    }

    for (size_t i = 0; i < res_size; i++)
    {
        jobject obj = MakeJObject(env, result[i]);

        if (!obj)
        {
            ThrowRuntimeException(env, "Couldn't create result object!");
            return nullptr;
        }

        env->SetObjectArrayElement(resultArr, static_cast<jsize>(i), obj);
        env->DeleteLocalRef(obj);
    }

    return resultArr;
}
