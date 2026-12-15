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

package org.photonvision.ncnn;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.opencv.core.Core;
import org.opencv.core.Mat;
import org.opencv.core.Point;
import org.opencv.core.Scalar;
import org.opencv.imgcodecs.Imgcodecs;
import org.opencv.imgproc.Imgproc;
import org.photonvision.jni.CombinedRuntimeLoader;
import org.photonvision.ncnn.NcnnJNI.NcnnResult;

public class NcnnTest {
    private static Path resourceRoot;

    @BeforeAll
    public static void initEnvironment() {
        try {
            CombinedRuntimeLoader.loadLibraries(NcnnTest.class, Core.NATIVE_LIBRARY_NAME);

            System.out.println(Core.getBuildInformation());
            System.out.println(Core.OpenCLApiCallError);

            System.out.println("Loading ncnn_jni");
            Path localSo = Path.of("cmake_build", "lib", "libncnn_jni.so").toAbsolutePath();
            Assumptions.assumeTrue(
                    Files.exists(localSo),
                    "Native library not found at " + localSo + " (run the native build first)");
            System.load(localSo.toString());

            // Gradle copies test resources under build/resources/test
            resourceRoot = Path.of("build", "resources", "test").toAbsolutePath();
            Assumptions.assumeTrue(
                    Files.isDirectory(resourceRoot), "Test resources not found at " + resourceRoot);
        } catch (IOException e) {
            throw new RuntimeException("Failed to initialize environment", e);
        }
    }

    private static String resourcePath(String... parts) {
        Path path = resourceRoot;
        for (String part : parts) {
            path = path.resolve(part);
        }
        Assumptions.assumeTrue(Files.exists(path), "Missing test resource: " + path);
        return path.toString();
    }

    private long createDetector(String binPath, String paramPath, int inputSize, int modelVersion) {
        System.out.println("Creating NCNN detector");
        long ptr = NcnnJNI.create(binPath, paramPath, inputSize, modelVersion);
        if (ptr == 0) {
            throw new RuntimeException("Failed to create NCNN detector");
        }
        System.out.println("NCNN detector created: " + ptr);
        return ptr;
    }

    private Mat loadImage(String imagePath) {
        System.out.println("Loading image: " + imagePath);
        Mat img = Imgcodecs.imread(imagePath);
        if (img.empty()) {
            throw new RuntimeException("Failed to load image: " + imagePath);
        }
        System.out.println("Image loaded: " + img.size() + " " + img.type());
        return img;
    }

    private double runDetection(long ptr, Mat img, String imagePath, boolean saveResult) {
        long startTime = System.nanoTime();
        NcnnResult[] ret = NcnnJNI.detect(ptr, img.getNativeObjAddr(), 0.25f, 0.45f);
        long endTime = System.nanoTime();
        double duration = (endTime - startTime) / 1_000_000.0;

        if (saveResult) {
            System.out.println("Detection results: " + Arrays.toString(ret));
            for (NcnnResult result : ret) {
                System.out.println("Result: " + result);

                Scalar color = new Scalar(0, 255, 0); // Green color is default for bounding box

                if (result.class_id == 0) {
                    color = new Scalar(255, 0, 0); // Blue for person
                } else if (result.class_id == 5) {
                    color = new Scalar(0, 0, 255); // Red for bus
                }

                // Draw bounding box on the image
                Point[] rectPoints = new Point[4];
                result.rect.points(rectPoints);
                for (int j = 0; j < 4; j++) {
                    Imgproc.line(img, rectPoints[j], rectPoints[(j + 1) % 4], color, 2, 8);
                }
            }

            String newImagePath =
                    imagePath.substring(0, imagePath.lastIndexOf('.')) + "_with_results.jpg";

            // Save the image with results
            Imgcodecs.imwrite(newImagePath, img);
            System.out.println("Results written to image and saved as " + newImagePath);
        }

        return duration;
    }

    /**
     * Run YOLO detection for a given model and input resolution.
     *
     * @param model model filename prefix under models/ (e.g. yolov8 or yolov11)
     * @param inputSize model / image resolution (e.g. 320 or 640)
     * @param imageName test image filename under images/
     * @param benchmark if true, run warmup + benchmark.iterations without saving; otherwise run once
     *     and save annotated results
     */
    private void runYolo(String model, int inputSize, String imageName, boolean benchmark) {
        String binPath = resourcePath("models", model + "-" + inputSize + ".ncnn.bin");
        String paramPath = resourcePath("models", model + "-" + inputSize + ".ncnn.param");
        String imagePath = resourcePath("images", imageName);

        long ptr = createDetector(binPath, paramPath, inputSize, 1);
        try {
            Mat img = loadImage(imagePath);

            if (!benchmark) {
                runDetection(ptr, img, imagePath, true);
                return;
            }

            int iterations = Integer.getInteger("benchmarkIterations", 300);
            int warmup = 5;
            int totalIterations = iterations + warmup;
            double[] durations = new double[iterations];

            System.out.println(
                    "Starting benchmark with "
                            + warmup
                            + " warmup iterations and "
                            + iterations
                            + " actual iterations.");

            for (int i = 0; i < totalIterations; i++) {
                double duration = runDetection(ptr, img, imagePath, false);
                if (i >= warmup) {
                    durations[i - warmup] = duration;
                }
            }

            double sum = 0;
            double min = Double.MAX_VALUE;
            double max = Double.MIN_VALUE;

            for (double d : durations) {
                sum += d;
                if (d < min) min = d;
                if (d > max) max = d;
            }

            double avg = sum / iterations;

            Arrays.sort(durations);
            double median =
                    durations.length % 2 == 0
                            ? (durations[durations.length / 2 - 1] + durations[durations.length / 2]) / 2.0
                            : durations[durations.length / 2];

            System.out.println(
                    "\n--- Benchmark Results (" + model + " " + inputSize + "x" + inputSize + ") ---");
            System.out.printf("Iterations: %d%n", iterations);
            System.out.printf("Avg Time: %.2f ms%n", avg);
            System.out.printf("Median Time: %.2f ms%n", median);
            System.out.printf("Min Time: %.2f ms%n", min);
            System.out.printf("Max Time: %.2f ms%n", max);
            System.out.println("-------------------------");
        } finally {
            System.out.println("Releasing NCNN detector");
            NcnnJNI.destroy(ptr);
        }
    }

    @Test
    public void testYoloV8Res320() {
        runYolo("yolov8", 320, "bus320.jpg", false);
    }

    @Test
    public void benchmarkYoloV8Res320() {
        runYolo("yolov8", 320, "bus320.jpg", true);
    }

    @Test
    public void testYoloV8Res640() {
        runYolo("yolov8", 640, "bus640.jpg", false);
    }

    @Test
    public void benchmarkYoloV8Res640() {
        runYolo("yolov8", 640, "bus640.jpg", true);
    }

    @Test
    public void testYoloV11Res320() {
        runYolo("yolov11", 320, "bus320.jpg", false);
    }

    @Test
    public void benchmarkYoloV11Res320() {
        runYolo("yolov11", 320, "bus320.jpg", true);
    }

    @Test
    public void testYoloV11Res640() {
        runYolo("yolov11", 640, "bus640.jpg", false);
    }

    @Test
    public void benchmarkYoloV11Res640() {
        runYolo("yolov11", 640, "bus640.jpg", true);
    }
}
