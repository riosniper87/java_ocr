package com.ocr.onnx;

import java.io.*;
import java.util.*;

public class BatchOcrTest {
    public static void main(String[] args) throws Exception {
        String modelsDir = "c:\\Users\\4250090\\Documents\\anaylsis\\OCR_proto\\java-ocr\\src\\main\\resources\\models";
        String imagesDir = "c:\\Users\\4250090\\Documents\\anaylsis\\OCR_proto\\images";
        int maxImages = 100;
        
        System.out.println("================================================================================");
        System.out.println("Korean OCR Batch Test - " + maxImages + " images");
        System.out.println("================================================================================");
        
        try (KoreanOcrEngine engine = new KoreanOcrEngine(modelsDir)) {
            File[] files = new File(imagesDir).listFiles((dir, name) -> 
                name.toLowerCase().endsWith(".jpg") || name.toLowerCase().endsWith(".jpeg") || name.toLowerCase().endsWith(".png"));
            
            if (files == null || files.length == 0) {
                System.out.println("No images found!");
                return;
            }
            
            Arrays.sort(files);
            int count = Math.min(files.length, maxImages);
            
            System.out.println("Processing " + count + " images...\n");
            System.out.println(String.format("%-50s | %s", "FILENAME", "ADDRESS"));
            System.out.println("--------------------------------------------------------------------------------");
            
            long totalTime = 0;
            int successCount = 0;
            
            for (int i = 0; i < count; i++) {
                File f = files[i];
                long start = System.currentTimeMillis();
                
                try {
                    List<KoreanOcrEngine.OcrResult> results = engine.recognize(f.getAbsolutePath());
                    String address = KoreanOcrEngine.extractAddress(results);
                    long elapsed = System.currentTimeMillis() - start;
                    totalTime += elapsed;
                    
                    String filename = f.getName();
                    if (filename.length() > 48) filename = filename.substring(0, 45) + "...";
                    
                    String addrDisplay = address != null ? address : "(not found)";
                    if (addrDisplay.length() > 60) addrDisplay = addrDisplay.substring(0, 57) + "...";
                    
                    System.out.println(String.format("%-50s | %s", filename, addrDisplay));
                    if (address != null) successCount++;
                    
                } catch (Exception e) {
                    System.out.println(String.format("%-50s | ERROR: %s", f.getName(), e.getMessage()));
                }
            }
            
            System.out.println("--------------------------------------------------------------------------------");
            System.out.println(String.format("Total: %d images, Address found: %d (%.1f%%)", count, successCount, 100.0*successCount/count));
            System.out.println(String.format("Avg time: %.0f ms/image", (double)totalTime/count));
        }
    }
}
