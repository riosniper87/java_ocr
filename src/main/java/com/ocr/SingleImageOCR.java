package com.ocr;

import com.benjaminwan.ocrlibrary.OcrResult;
import com.benjaminwan.ocrlibrary.OcrEngine;
import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import io.github.mymonstercat.Model;
import io.github.mymonstercat.ocr.InferenceEngine;
import io.github.mymonstercat.ocr.config.HardwareConfig;
import io.github.mymonstercat.ocr.config.ParamConfig;
import io.github.mymonstercat.JarFileUtil;

import java.io.File;
import java.nio.file.*;
import java.util.*;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * 단일 이미지 OCR CLI - Node.js에서 호출용
 * Usage: java -cp <jar> com.ocr.SingleImageOCR <image_path>
 * Output: JSON 형식 결과
 * 
 * 한국어 모델 사용 (PPOCRv3 기반):
 * - korean_models/ch_PP-OCRv3_det_infer.onnx (det 모델)
 * - korean_models/ch_ppocr_mobile_v2.0_cls_infer.onnx (cls 모델)
 * - korean_models/korean_PP-OCRv3_rec_infer.onnx (rec 모델)
 * - korean_models/korean_dict.txt (문자 사전)
 */
public class SingleImageOCR {
    
    // 한국어 모델 경로 (JAR 위치 기준)
    private static final String KOREAN_DET_MODEL = "korean_models/ch_PP-OCRv3_det_infer.onnx";
    private static final String KOREAN_CLS_MODEL = "korean_models/ch_ppocr_mobile_v2.0_cls_infer.onnx";
    private static final String KOREAN_REC_MODEL = "korean_models/korean_PP-OCRv3_rec_infer.onnx";
    private static final String KOREAN_DICT = "korean_models/korean_dict.txt";
    
    // 주소 패턴
    private static final Pattern ROAD_ADDRESS_PATTERN = Pattern.compile(
        "(?:서울|부산|대구|인천|광주|대전|울산|세종|경기|강원|충북|충남|전북|전남|경북|경남|제주)" +
        "(?:특별시|광역시|특별자치시|특별자치도|도)?\\s*" +
        "(?:[가-힣]+(?:시|군|구))\\s*" +
        "(?:[가-힣0-9]+(?:로|길))\\s*" +
        "[0-9\\-,\\s가-힣\\(\\)]+"
    );
    
    private static final Pattern JIBUN_ADDRESS_PATTERN = Pattern.compile(
        "(?:서울|부산|대구|인천|광주|대전|울산|세종|경기|강원|충북|충남|전북|전남|경북|경남|제주)" +
        "(?:특별시|광역시|특별자치시|특별자치도|도)?\\s*" +
        "(?:[가-힣]+(?:시|군|구))\\s*" +
        "(?:[가-힣]+(?:읍|면|동|리|가))\\s*" +
        "[0-9\\-,\\s가-힣\\(\\)번지]+"
    );
    
    public static void main(String[] args) {
        Gson gson = new GsonBuilder().disableHtmlEscaping().create();
        Map<String, Object> result = new HashMap<>();
        
        if (args.length < 1) {
            result.put("success", false);
            result.put("error", "Usage: SingleImageOCR <image_path>");
            result.put("texts", Collections.emptyList());
            System.out.println(gson.toJson(result));
            return;
        }
        
        String imagePath = args[0];
        File imageFile = new File(imagePath);
        
        if (!imageFile.exists()) {
            result.put("success", false);
            result.put("error", "File not found: " + imagePath);
            result.put("texts", Collections.emptyList());
            System.out.println(gson.toJson(result));
            return;
        }
        
        try {
            // 한국어 모델 경로 설정
            // JAR 파일 위치를 기준으로 korean_models 폴더 찾기
            String jarDir = new File(SingleImageOCR.class.getProtectionDomain()
                .getCodeSource().getLocation().toURI()).getParent();
            
            // target 폴더의 부모(java-ocr)에서 korean_models 찾기
            Path basePath = Paths.get(jarDir).getParent();
            Path koreanDetModel = basePath.resolve(KOREAN_DET_MODEL);
            Path koreanClsModel = basePath.resolve(KOREAN_CLS_MODEL);
            Path koreanRecModel = basePath.resolve(KOREAN_REC_MODEL);
            Path koreanDict = basePath.resolve(KOREAN_DICT);
            
            // RapidOcr-Java 임시 모델 디렉토리 (엔진 초기화 전에 미리 준비)
            String tempDir = JarFileUtil.TEMP_DIR + "/onnx";
            Path tempDirPath = Paths.get(tempDir);
            
            // 한국어 모델 파일 존재 확인 및 복사 (엔진 초기화 전에!)
            boolean useKorean = false;
            if (Files.exists(koreanDetModel) && Files.exists(koreanClsModel) && 
                Files.exists(koreanRecModel) && Files.exists(koreanDict)) {
                // 임시 디렉토리 생성
                Files.createDirectories(tempDirPath);
                
                // PPOCRv3 한국어 모델 세트로 복사 (V4 파일명으로 덮어쓰기)
                Path targetDetModel = tempDirPath.resolve("ch_PP-OCRv4_det_infer.onnx");
                Path targetClsModel = tempDirPath.resolve("ch_ppocr_mobile_v2.0_cls_infer.onnx");
                Path targetRecModel = tempDirPath.resolve("ch_PP-OCRv4_rec_infer.onnx");
                Path targetDict = tempDirPath.resolve("ppocr_keys_v1.txt");
                
                Files.copy(koreanDetModel, targetDetModel, StandardCopyOption.REPLACE_EXISTING);
                Files.copy(koreanClsModel, targetClsModel, StandardCopyOption.REPLACE_EXISTING);
                Files.copy(koreanRecModel, targetRecModel, StandardCopyOption.REPLACE_EXISTING);
                Files.copy(koreanDict, targetDict, StandardCopyOption.REPLACE_EXISTING);
                
                useKorean = true;
                System.err.println("[INFO] Korean OCR models prepared (PPOCRv3 based)");
            } else {
                System.err.println("[WARN] Korean model not found, using default Chinese model");
                System.err.println("[WARN] Expected files:");
                System.err.println("  - " + koreanDetModel);
                System.err.println("  - " + koreanClsModel);
                System.err.println("  - " + koreanRecModel);
                System.err.println("  - " + koreanDict);
            }
            
            // 모델 복사 후 엔진 초기화
            InferenceEngine engine = InferenceEngine.getInstance(Model.ONNX_PPOCR_V4);
            
            if (useKorean) {
                System.err.println("[INFO] Engine initialized with Korean model");
            }
            
            OcrResult ocrResult = engine.runOcr(imagePath);
            
            if (ocrResult == null || ocrResult.getStrRes() == null || ocrResult.getStrRes().isEmpty()) {
                result.put("success", false);
                result.put("error", "No text detected");
                result.put("texts", Collections.emptyList());
                System.out.println(gson.toJson(result));
                return;
            }
            
            String ocrText = ocrResult.getStrRes();
            List<String> texts = Arrays.asList(ocrText.split("\n"));
            
            // 주소 추출
            Map<String, Object> addressResult = extractAddresses(texts);
            
            result.put("success", true);
            result.put("texts", texts);
            result.put("hq_address", addressResult.get("hq_address"));
            result.put("bs_address", addressResult.get("bs_address"));
            result.put("all_addresses", addressResult.get("all_addresses"));
            result.put("raw_text", ocrText);
            
            System.out.println(gson.toJson(result));
            
        } catch (Exception e) {
            result.put("success", false);
            result.put("error", e.getMessage());
            result.put("texts", Collections.emptyList());
            System.out.println(gson.toJson(result));
        }
    }
    
    private static Map<String, Object> extractAddresses(List<String> texts) {
        String fullText = String.join("\n", texts);
        Map<String, Object> result = new HashMap<>();
        
        String hqAddress = null;
        String bsAddress = null;
        
        // 1. 라벨로 찾기
        for (int i = 0; i < texts.size(); i++) {
            String line = texts.get(i);
            
            if (line.contains("본점") && line.contains("소재지")) {
                if (i + 1 < texts.size()) {
                    hqAddress = cleanAddress(texts.get(i + 1));
                }
            }
            
            if (line.contains("사업장") && line.contains("소재지")) {
                if (i + 1 < texts.size()) {
                    bsAddress = cleanAddress(texts.get(i + 1));
                }
            }
            
            if (bsAddress == null && line.contains("소재지") && !line.contains("본점") && !line.contains("사업장")) {
                if (i + 1 < texts.size()) {
                    bsAddress = cleanAddress(texts.get(i + 1));
                }
            }
        }
        
        // 2. 정규표현식으로 모든 주소 찾기
        Set<String> allAddresses = new LinkedHashSet<>();
        
        Matcher roadMatcher = ROAD_ADDRESS_PATTERN.matcher(fullText);
        while (roadMatcher.find()) {
            allAddresses.add(cleanAddress(roadMatcher.group()));
        }
        
        Matcher jibunMatcher = JIBUN_ADDRESS_PATTERN.matcher(fullText);
        while (jibunMatcher.find()) {
            allAddresses.add(cleanAddress(jibunMatcher.group()));
        }
        
        List<String> addressList = new ArrayList<>(allAddresses);
        
        // 3. 라벨로 못 찾은 경우 발견된 주소에서 할당
        if (hqAddress == null && !addressList.isEmpty()) {
            hqAddress = addressList.get(0);
        }
        if (bsAddress == null && addressList.size() > 1) {
            bsAddress = addressList.get(1);
        } else if (bsAddress == null && !addressList.isEmpty()) {
            bsAddress = addressList.get(0);
        }
        
        result.put("hq_address", hqAddress);
        result.put("bs_address", bsAddress);
        result.put("all_addresses", addressList);
        
        return result;
    }
    
    private static String cleanAddress(String addr) {
        if (addr == null) return null;
        return addr
            .replaceAll("[\\n\\r\\t]", " ")
            .replaceAll("\\s+", " ")
            .replaceAll("^[:\\-\\s]+", "")
            .replaceAll("[:\\-\\s]+$", "")
            .trim();
    }
}
