package com.ocr;

import com.google.gson.Gson;
import net.sourceforge.tess4j.Tesseract;
import net.sourceforge.tess4j.TesseractException;

import java.io.File;
import java.util.*;

/**
 * Tess4J 기반 한국어 OCR
 * 
 * 사용법:
 *   java -cp target/b2b-ocr-processor-1.0.0.jar com.ocr.Tess4jOCR <이미지경로>
 * 
 * 출력: JSON 형식
 *   {"texts": ["줄1", "줄2", ...], "success": true/false, "error": "..."}
 */
public class Tess4jOCR {
    
    // tessdata 폴더 경로 (한국어 데이터 필요)
    private static final String TESSDATA_PATH = "tessdata";
    
    public static void main(String[] args) {
        Gson gson = new Gson();
        Map<String, Object> result = new LinkedHashMap<>();
        
        if (args.length < 1) {
            result.put("texts", Collections.emptyList());
            result.put("success", false);
            result.put("error", "Usage: Tess4jOCR <image_path>");
            System.out.println(gson.toJson(result));
            return;
        }
        
        String imagePath = args[0];
        File imageFile = new File(imagePath);
        
        if (!imageFile.exists()) {
            result.put("texts", Collections.emptyList());
            result.put("success", false);
            result.put("error", "File not found: " + imagePath);
            System.out.println(gson.toJson(result));
            return;
        }
        
        try {
            // Tesseract 인스턴스 생성
            Tesseract tesseract = new Tesseract();
            
            // tessdata 경로 설정 (JAR 위치 기준)
            String jarDir = new File(Tess4jOCR.class.getProtectionDomain()
                .getCodeSource().getLocation().toURI()).getParent();
            File tessdataDir = new File(jarDir).getParentFile().toPath()
                .resolve(TESSDATA_PATH).toFile();
            
            if (!tessdataDir.exists()) {
                // 현재 작업 디렉토리에서도 찾기
                tessdataDir = new File(TESSDATA_PATH);
            }
            
            if (!tessdataDir.exists()) {
                result.put("texts", Collections.emptyList());
                result.put("success", false);
                result.put("error", "tessdata folder not found. Please download Korean traineddata.");
                System.out.println(gson.toJson(result));
                return;
            }
            
            System.err.println("[INFO] tessdata path: " + tessdataDir.getAbsolutePath());
            tesseract.setDatapath(tessdataDir.getAbsolutePath());
            
            // 한국어 + 영어 설정
            tesseract.setLanguage("kor+eng");
            
            // OCR 엔진 모드: LSTM + Legacy (더 강건)
            tesseract.setOcrEngineMode(1);
            
            // 페이지 세그먼트 모드: 6 = Assume uniform block of text
            tesseract.setPageSegMode(6);
            
            // 추가 설정
            tesseract.setTessVariable("user_defined_dpi", "300");
            tesseract.setTessVariable("preserve_interword_spaces", "1");
            
            System.err.println("[INFO] Starting OCR...");
            long startTime = System.currentTimeMillis();
            
            // OCR 실행
            String ocrText = tesseract.doOCR(imageFile);
            
            long elapsed = System.currentTimeMillis() - startTime;
            System.err.println("[INFO] OCR completed in " + elapsed + "ms");
            
            // 텍스트를 줄 단위로 분리
            String[] lines = ocrText.split("\n");
            List<String> texts = new ArrayList<>();
            for (String line : lines) {
                String trimmed = line.trim();
                if (!trimmed.isEmpty()) {
                    texts.add(trimmed);
                }
            }
            
            result.put("texts", texts);
            result.put("success", true);
            result.put("raw_text", ocrText);
            
        } catch (TesseractException e) {
            result.put("texts", Collections.emptyList());
            result.put("success", false);
            result.put("error", "Tesseract error: " + e.getMessage());
            System.err.println("[ERROR] " + e.getMessage());
        } catch (Exception e) {
            result.put("texts", Collections.emptyList());
            result.put("success", false);
            result.put("error", e.getMessage());
            System.err.println("[ERROR] " + e.getMessage());
        }
        
        System.out.println(gson.toJson(result));
    }
}
