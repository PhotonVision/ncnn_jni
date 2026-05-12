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
import org.junit.jupiter.api.Test;
import org.opencv.core.Core;
import org.opencv.core.Mat;
import org.opencv.core.Point;
import org.opencv.core.Scalar;
import org.opencv.imgcodecs.Imgcodecs;
import org.opencv.imgproc.Imgproc;
import org.photonvision.jni.CombinedRuntimeLoader;
import org.photonvision.ncnn.NcnnJNI.NcnnResult;
import org.photonvision.ncnn.NcnnJNI.NcnnSource;

public class NcnnTest {
    public void testModel(String binPath, String paramPath, String imagePath, int modelVersion) {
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

            System.out.println("Loading image: " + imagePath);
            Mat img = Imgcodecs.imread(imagePath);

            if (img.empty()) {
                throw new RuntimeException("Failed to load image");
            }

            System.out.println("Image loaded: " + img.size() + " " + img.type());

            System.out.println("Creating NCNN detector");

            long ptr = NcnnJNI.create(binPath, paramPath, modelVersion, NcnnSource.CPU.value());

            if (ptr == 0) {
                throw new RuntimeException("Failed to create NCNN detector");
            }

            System.out.println("NCNN detector created: " + ptr);

            NcnnResult[] ret = NcnnJNI.detect(ptr, img.getNativeObjAddr(), 0.25f, 0.45f);

            System.out.println("Detection results: " + Arrays.toString(ret));

            System.out.println("Releasing NCNN detector");
            NcnnJNI.destroy(ptr);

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

            String newImagePath = imagePath.substring(0, imagePath.lastIndexOf('.')) + "_with_results.jpg";

            // Save the image with results
            Imgcodecs.imwrite(newImagePath, img);
            System.out.println("Results written to image and saved as " + newImagePath);
        } catch (IOException e) {
            e.printStackTrace();
        }
    }

    @Test
    public void testYoloV8With320Res() {
        String binPath = "src/test/resources/models/yolov8-320.ncnn.bin";
        String paramPath = "src/test/resources/models/yolov8-320.ncnn.param";

        testModel(binPath, paramPath, "src/test/resources/images/bus320.jpg", 1);
    }
}
