package com.ocr.onnx;

import ai.onnxruntime.*;
import nu.pattern.OpenCV;

import org.opencv.core.*;
import org.opencv.imgcodecs.Imgcodecs;
import org.opencv.imgproc.Imgproc;

import java.io.*;
import java.nio.FloatBuffer;
import java.nio.file.*;
import java.util.*;

/**
 * ONNX Runtime을 직접 사용한 한국어 OCR 엔진
 * PPOCRv4/v5 모델 기반 (Python 의존성 없음)
 */
public class KoreanOcrEngine implements AutoCloseable {
    
    private OrtEnvironment env;
    private OrtSession detSession;  // 텍스트 검출
    private OrtSession recSession;  // 텍스트 인식
    private String[] dictionary;    // 한국어 사전
    
    // 모델 파일 경로
    private final String detModelPath;
    private final String recModelPath;
    private final String dictPath;
    
    // 전처리 파라미터
    private static final float[] MEAN = {0.485f, 0.456f, 0.406f};
    private static final float[] STD = {0.229f, 0.224f, 0.225f};
    private static final int REC_IMAGE_HEIGHT = 48;  // PPOCRv5 recognition height
    
    static {
        // OpenCV 네이티브 라이브러리 로드
        OpenCV.loadLocally();
    }
    
    public KoreanOcrEngine(String modelsDir) throws OrtException, IOException {
        this.detModelPath = modelsDir + "/ch_PP-OCRv4_det_infer.onnx";
        this.recModelPath = modelsDir + "/korean_PP-OCRv5_rec_mobile_infer_ir9.onnx";
        this.dictPath = modelsDir + "/ppocrv5_korean_dict.txt";
        
        initialize();
    }
    
    private void initialize() throws OrtException, IOException {
        System.out.println("ONNX Runtime 초기화 중...");
        
        // ONNX Runtime 환경 생성
        env = OrtEnvironment.getEnvironment();
        
        // 세션 옵션 설정
        OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
        opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
        
        // Detection 모델 로드
        System.out.println("  Detection 모델 로드: " + detModelPath);
        if (!new File(detModelPath).exists()) {
            throw new FileNotFoundException("Detection 모델 파일을 찾을 수 없습니다: " + detModelPath);
        }
        detSession = env.createSession(detModelPath, opts);
        
        // Recognition 모델 로드
        System.out.println("  Recognition 모델 로드: " + recModelPath);
        if (!new File(recModelPath).exists()) {
            throw new FileNotFoundException("Recognition 모델 파일을 찾을 수 없습니다: " + recModelPath);
        }
        recSession = env.createSession(recModelPath, opts);
        
        // 사전 로드
        System.out.println("  사전 로드: " + dictPath);
        loadDictionary();
        
        System.out.println("ONNX Runtime 초기화 완료!");
    }
    
    private void loadDictionary() throws IOException {
        List<String> chars = new ArrayList<>();
        // PPOCRv5: index 0 is blank token (used by CTC)
        chars.add("");  // blank at index 0
        
        try (BufferedReader reader = new BufferedReader(
                new InputStreamReader(new FileInputStream(dictPath), "UTF-8"))) {
            String line;
            while ((line = reader.readLine()) != null) {
                chars.add(line);
            }
        }
        // PPOCRv5에서는 마지막에 blank를 추가하지 않음
        
        dictionary = chars.toArray(new String[0]);
        System.out.println("  사전 크기: " + dictionary.length + " 문자 (blank 포함)");
    }
    
    /**
     * OCR 실행
     */
    public List<OcrResult> recognize(String imagePath) throws OrtException {
        System.out.println("OCR 실행: " + imagePath);
        long startTime = System.currentTimeMillis();
        
        // 이미지 로드
        Mat image = Imgcodecs.imread(imagePath);
        if (image.empty()) {
            throw new RuntimeException("이미지 로드 실패: " + imagePath);
        }
        System.out.println("  이미지 크기: " + image.width() + "x" + image.height());
        
        List<OcrResult> results = new ArrayList<>();
        
        // 1. 텍스트 영역 검출
        List<Rect> textBoxes = detectText(image);
        System.out.println("  검출된 텍스트 영역: " + textBoxes.size() + "개");
        
        // 2. 각 영역에서 텍스트 인식
        for (int i = 0; i < textBoxes.size(); i++) {
            Rect box = textBoxes.get(i);
            
            // 영역 crop (경계 체크)
            int x = Math.max(0, box.x);
            int y = Math.max(0, box.y);
            int w = Math.min(box.width, image.width() - x);
            int h = Math.min(box.height, image.height() - y);
            
            if (w <= 0 || h <= 0) continue;
            
            Mat cropped = new Mat(image, new Rect(x, y, w, h));
            
            // 텍스트 인식
            String text = recognizeText(cropped);
            float confidence = 0.9f;  // TODO: 실제 confidence 계산
            
            if (!text.isEmpty()) {
                results.add(new OcrResult(text, confidence, box));
            }
            
            cropped.release();
        }
        
        long elapsed = System.currentTimeMillis() - startTime;
        System.out.println("  총 소요 시간: " + elapsed + "ms");
        
        image.release();
        return results;
    }
    
    /**
     * 텍스트 영역 검출 (Detection)
     */
    private List<Rect> detectText(Mat image) throws OrtException {
        // 이미지 전처리
        int targetSize = 960;  // max side length
        float scale = Math.min(1.0f, (float) targetSize / Math.max(image.width(), image.height()));
        
        int newWidth = (int) (image.width() * scale);
        int newHeight = (int) (image.height() * scale);
        
        // 32의 배수로 패딩
        newWidth = ((newWidth + 31) / 32) * 32;
        newHeight = ((newHeight + 31) / 32) * 32;
        
        Mat resized = new Mat();
        Imgproc.resize(image, resized, new Size(newWidth, newHeight));
        
        // BGR -> RGB 변환 및 정규화
        float[] inputData = preprocessForDetection(resized);
        
        // ONNX 추론
        long[] shape = {1, 3, newHeight, newWidth};
        OnnxTensor inputTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(inputData), shape);
        
        Map<String, OnnxTensor> inputs = new HashMap<>();
        String inputName = detSession.getInputNames().iterator().next();
        inputs.put(inputName, inputTensor);
        
        OrtSession.Result output = detSession.run(inputs);
        
        // 출력 처리 - probability map에서 텍스트 영역 추출
        float[][][][] probMap = (float[][][][]) output.get(0).getValue();
        
        List<Rect> boxes = extractBoxesFromProbMap(probMap[0][0], image.width(), image.height(), 
                                                    newWidth, newHeight);
        
        inputTensor.close();
        output.close();
        resized.release();
        
        return boxes;
    }
    
    /**
     * Detection 모델 입력 전처리
     */
    private float[] preprocessForDetection(Mat image) {
        int h = image.rows();
        int w = image.cols();
        float[] data = new float[3 * h * w];
        
        byte[] pixels = new byte[h * w * 3];
        image.get(0, 0, pixels);
        
        // BGR -> RGB, normalize, CHW format
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int idx = (y * w + x) * 3;
                
                // BGR -> RGB
                float b = (pixels[idx] & 0xFF) / 255.0f;
                float g = (pixels[idx + 1] & 0xFF) / 255.0f;
                float r = (pixels[idx + 2] & 0xFF) / 255.0f;
                
                // Normalize
                r = (r - MEAN[0]) / STD[0];
                g = (g - MEAN[1]) / STD[1];
                b = (b - MEAN[2]) / STD[2];
                
                // CHW format
                data[0 * h * w + y * w + x] = r;
                data[1 * h * w + y * w + x] = g;
                data[2 * h * w + y * w + x] = b;
            }
        }
        
        return data;
    }
    
    /**
     * Probability map에서 텍스트 박스 추출
     */
    private List<Rect> extractBoxesFromProbMap(float[][] probMap, int origW, int origH, 
                                                int resizedW, int resizedH) {
        List<Rect> boxes = new ArrayList<>();
        
        int h = probMap.length;
        int w = probMap[0].length;
        
        float threshold = 0.3f;
        
        // 간단한 연결 요소 분석 (Connected Component)
        boolean[][] visited = new boolean[h][w];
        
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                if (probMap[y][x] > threshold && !visited[y][x]) {
                    // BFS로 연결된 영역 찾기
                    int[] bounds = findConnectedRegion(probMap, visited, x, y, threshold);
                    
                    if (bounds != null) {
                        // 원본 이미지 좌표로 변환
                        float scaleX = (float) origW / resizedW;
                        float scaleY = (float) origH / resizedH;
                        
                        int bx = (int) (bounds[0] * scaleX);
                        int by = (int) (bounds[1] * scaleY);
                        int bw = (int) ((bounds[2] - bounds[0]) * scaleX);
                        int bh = (int) ((bounds[3] - bounds[1]) * scaleY);
                        
                        // 최소 크기 필터링
                        if (bw > 5 && bh > 5) {
                            // 약간의 패딩 추가
                            int pad = 2;
                            boxes.add(new Rect(
                                Math.max(0, bx - pad),
                                Math.max(0, by - pad),
                                Math.min(origW - bx + pad, bw + 2 * pad),
                                Math.min(origH - by + pad, bh + 2 * pad)
                            ));
                        }
                    }
                }
            }
        }
        
        // Y좌표로 정렬 (위에서 아래로)
        boxes.sort((a, b) -> {
            if (Math.abs(a.y - b.y) < 20) {
                return Integer.compare(a.x, b.x);
            }
            return Integer.compare(a.y, b.y);
        });
        
        return boxes;
    }
    
    /**
     * BFS로 연결된 영역 찾기
     */
    private int[] findConnectedRegion(float[][] probMap, boolean[][] visited, 
                                       int startX, int startY, float threshold) {
        int h = probMap.length;
        int w = probMap[0].length;
        
        int minX = startX, maxX = startX;
        int minY = startY, maxY = startY;
        int count = 0;
        
        Queue<int[]> queue = new LinkedList<>();
        queue.add(new int[]{startX, startY});
        visited[startY][startX] = true;
        
        int[] dx = {-1, 0, 1, 0, -1, -1, 1, 1};
        int[] dy = {0, -1, 0, 1, -1, 1, -1, 1};
        
        while (!queue.isEmpty()) {
            int[] pos = queue.poll();
            int x = pos[0], y = pos[1];
            count++;
            
            minX = Math.min(minX, x);
            maxX = Math.max(maxX, x);
            minY = Math.min(minY, y);
            maxY = Math.max(maxY, y);
            
            for (int i = 0; i < 8; i++) {
                int nx = x + dx[i];
                int ny = y + dy[i];
                
                if (nx >= 0 && nx < w && ny >= 0 && ny < h &&
                    !visited[ny][nx] && probMap[ny][nx] > threshold) {
                    visited[ny][nx] = true;
                    queue.add(new int[]{nx, ny});
                }
            }
        }
        
        // 최소 픽셀 수 필터링
        if (count < 10) {
            return null;
        }
        
        return new int[]{minX, minY, maxX, maxY};
    }
    
    /**
     * 텍스트 인식 (Recognition)
     */
    private String recognizeText(Mat image) throws OrtException {
        // 이미지 전처리 - 높이를 48로 고정하고 비율 유지
        int targetHeight = REC_IMAGE_HEIGHT;
        float ratio = (float) targetHeight / image.height();
        int targetWidth = (int) (image.width() * ratio);
        
        // 최소 너비 보장
        targetWidth = Math.max(targetWidth, 10);
        
        Mat resized = new Mat();
        Imgproc.resize(image, resized, new Size(targetWidth, targetHeight));
        
        // 전처리
        float[] inputData = preprocessForRecognition(resized);
        
        // ONNX 추론
        long[] shape = {1, 3, targetHeight, targetWidth};
        OnnxTensor inputTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(inputData), shape);
        
        Map<String, OnnxTensor> inputs = new HashMap<>();
        String inputName = recSession.getInputNames().iterator().next();
        inputs.put(inputName, inputTensor);
        
        OrtSession.Result output = recSession.run(inputs);
        
        // CTC 디코딩
        float[][][] logits = (float[][][]) output.get(0).getValue();
        String text = ctcDecode(logits[0]);
        
        inputTensor.close();
        output.close();
        resized.release();
        
        return text;
    }
    
    /**
     * Recognition 모델 입력 전처리
     */
    private float[] preprocessForRecognition(Mat image) {
        int h = image.rows();
        int w = image.cols();
        float[] data = new float[3 * h * w];
        
        byte[] pixels = new byte[h * w * 3];
        image.get(0, 0, pixels);
        
        // BGR -> RGB, normalize to [-1, 1], CHW format
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int idx = (y * w + x) * 3;
                
                float b = (pixels[idx] & 0xFF) / 255.0f;
                float g = (pixels[idx + 1] & 0xFF) / 255.0f;
                float r = (pixels[idx + 2] & 0xFF) / 255.0f;
                
                // Normalize to [-1, 1]
                r = (r - 0.5f) / 0.5f;
                g = (g - 0.5f) / 0.5f;
                b = (b - 0.5f) / 0.5f;
                
                // CHW format
                data[0 * h * w + y * w + x] = r;
                data[1 * h * w + y * w + x] = g;
                data[2 * h * w + y * w + x] = b;
            }
        }
        
        return data;
    }
    
    /**
     * CTC 디코딩 - logits를 텍스트로 변환
     */
    private String ctcDecode(float[][] logits) {
        StringBuilder result = new StringBuilder();
        int prevIdx = -1;
        int blankIdx = 0;  // PPOCRv5: blank is at index 0
        
        for (float[] timestep : logits) {
            // argmax
            int maxIdx = 0;
            float maxVal = timestep[0];
            for (int i = 1; i < timestep.length; i++) {
                if (timestep[i] > maxVal) {
                    maxVal = timestep[i];
                    maxIdx = i;
                }
            }
            
            // CTC rule: 중복 제거, blank 무시
            if (maxIdx != prevIdx && maxIdx != blankIdx) {
                if (maxIdx < dictionary.length) {
                    result.append(dictionary[maxIdx]);
                }
            }
            prevIdx = maxIdx;
        }
        
        return result.toString().trim();
    }
    
    @Override
    public void close() {
        try {
            if (detSession != null) detSession.close();
            if (recSession != null) recSession.close();
            if (env != null) env.close();
        } catch (Exception e) {
            e.printStackTrace();
        }
    }
    
    /**
     * OCR 결과 클래스
     */
    public static class OcrResult {
        public final String text;
        public final float confidence;
        public final Rect boundingBox;
        
        public OcrResult(String text, float confidence, Rect boundingBox) {
            this.text = text;
            this.confidence = confidence;
            this.boundingBox = boundingBox;
        }
        
        @Override
        public String toString() {
            return String.format("[%.2f] %s", confidence, text);
        }
    }
    
    /**
     * 사업자등록증에서 사업장 소재지(주소) 추출
     * @param results OCR 결과 리스트
     * @return 추출된 주소 (없으면 null)
     */
    public static String extractAddress(List<OcrResult> results) {
        if (results == null || results.isEmpty()) {
            return null;
        }
        
        // 전체 텍스트 합치기
        StringBuilder fullText = new StringBuilder();
        for (OcrResult r : results) {
            fullText.append(r.text).append("\n");
        }
        String text = fullText.toString();
        
        // 주소 관련 키워드 패턴 (우선순위 순)
        String[] addressPatterns = {
            "사업장\\s*소재지\\s*[:：]?\\s*(.+?)(?=\\n|본점|법인|사업자|$)",
            "사업장소재지\\s*[:：]?\\s*(.+?)(?=\\n|본점|법인|사업자|$)",
            "본점\\s*소재지\\s*[:：]?\\s*(.+?)(?=\\n|사업장|법인|사업자|$)",
            "본점소재지\\s*[:：]?\\s*(.+?)(?=\\n|사업장|법인|사업자|$)",
            "소재지\\s*[:：]?\\s*(.+?)(?=\\n|$)",
            "주\\s*소\\s*[:：]?\\s*(.+?)(?=\\n|$)"
        };
        
        for (String pattern : addressPatterns) {
            java.util.regex.Pattern p = java.util.regex.Pattern.compile(pattern, 
                java.util.regex.Pattern.CASE_INSENSITIVE | java.util.regex.Pattern.MULTILINE);
            java.util.regex.Matcher m = p.matcher(text);
            
            if (m.find()) {
                String address = m.group(1).trim();
                // 불필요한 문자 정리
                address = cleanAddress(address);
                if (address != null && !address.isEmpty()) {
                    return address;
                }
            }
        }
        
        // 패턴 매칭 실패시, 각 라인에서 직접 찾기
        for (OcrResult r : results) {
            String line = r.text;
            if (containsAddressKeyword(line)) {
                String address = extractAddressFromLine(line);
                if (address != null && !address.isEmpty()) {
                    return address;
                }
            }
        }
        
        return null;
    }
    
    /**
     * 라인에 주소 키워드가 포함되어 있는지 확인
     */
    private static boolean containsAddressKeyword(String line) {
        String[] keywords = {"사업장소재지", "사업장 소재지", "본점소재지", "본점 소재지", "소재지", "주소"};
        String lowerLine = line.toLowerCase();
        for (String keyword : keywords) {
            if (lowerLine.contains(keyword)) {
                return true;
            }
        }
        return false;
    }
    
    /**
     * 라인에서 주소 부분 추출
     */
    private static String extractAddressFromLine(String line) {
        // "소재지:" 또는 "소재지 :" 등의 구분자 이후 텍스트 추출
        String[] separators = {"소재지:", "소재지 :", "소재지：", "주소:", "주소 :", "주소：", ":"};
        
        for (String sep : separators) {
            int idx = line.indexOf(sep);
            if (idx >= 0) {
                String address = line.substring(idx + sep.length()).trim();
                return cleanAddress(address);
            }
        }
        
        return null;
    }
    
    /**
     * 주소 문자열 정리
     */
    private static String cleanAddress(String address) {
        if (address == null) return null;
        
        // 앞뒤 공백 제거
        address = address.trim();
        
        // 특수문자 정리
        address = address.replaceAll("^[:\\s：]+", "");  // 앞쪽 콜론/공백 제거
        address = address.replaceAll("[\\s]{2,}", " ");  // 연속 공백을 하나로
        
        // . 을 , 로 변환
        address = address.replace(".", ",");
        
        // 주소 끝에 올 수 있는 불필요한 부분 제거
        String[] endPatterns = {"업태", "종목", "업종", "대표자", "성명", "상호"};
        for (String endPattern : endPatterns) {
            int idx = address.indexOf(endPattern);
            if (idx > 0) {
                address = address.substring(0, idx).trim();
            }
        }
        
        return address.isEmpty() ? null : address;
    }
    
    /**
     * 사업자등록증 정보 추출 결과
     */
    public static class BusinessRegistrationInfo {
        public String address;           // 사업장 소재지
        public String businessNumber;    // 사업자등록번호
        public String companyName;       // 상호/법인명
        public String representative;    // 대표자
        public String fullText;          // 전체 텍스트
        
        @Override
        public String toString() {
            return String.format(
                "사업자등록증 정보:\n" +
                "  - 사업장소재지: %s\n" +
                "  - 사업자등록번호: %s\n" +
                "  - 상호/법인명: %s\n" +
                "  - 대표자: %s",
                address != null ? address : "(미인식)",
                businessNumber != null ? businessNumber : "(미인식)",
                companyName != null ? companyName : "(미인식)",
                representative != null ? representative : "(미인식)"
            );
        }
    }
    
    /**
     * 사업자등록증 전체 정보 추출
     */
    public static BusinessRegistrationInfo extractBusinessInfo(List<OcrResult> results) {
        BusinessRegistrationInfo info = new BusinessRegistrationInfo();
        
        if (results == null || results.isEmpty()) {
            return info;
        }
        
        StringBuilder fullText = new StringBuilder();
        for (OcrResult r : results) {
            fullText.append(r.text).append("\n");
        }
        info.fullText = fullText.toString();
        
        // 사업장 소재지 추출
        info.address = extractAddress(results);
        
        // 사업자등록번호 추출 (XXX-XX-XXXXX 패턴)
        java.util.regex.Pattern bizNumPattern = java.util.regex.Pattern.compile(
            "(\\d{3}[-]?\\d{2}[-]?\\d{5})");
        java.util.regex.Matcher bizNumMatcher = bizNumPattern.matcher(info.fullText);
        if (bizNumMatcher.find()) {
            info.businessNumber = bizNumMatcher.group(1);
        }
        
        // 법인명/상호 추출
        String[] companyPatterns = {"법인명", "상호", "단체명", "회사명"};
        for (OcrResult r : results) {
            for (String keyword : companyPatterns) {
                if (r.text.contains(keyword)) {
                    String companyPart = r.text;
                    int idx = companyPart.indexOf(keyword);
                    if (idx >= 0) {
                        String extracted = companyPart.substring(idx + keyword.length())
                            .replaceAll("^[:\\s：()（）\\[\\]{}]+", "")
                            .trim();
                        if (!extracted.isEmpty() && info.companyName == null) {
                            info.companyName = extracted;
                        }
                    }
                }
            }
        }
        
        // 대표자 추출
        String[] repPatterns = {"대표자", "대표", "성명"};
        for (OcrResult r : results) {
            for (String keyword : repPatterns) {
                if (r.text.contains(keyword) && !r.text.contains("소재지")) {
                    String repPart = r.text;
                    int idx = repPart.indexOf(keyword);
                    if (idx >= 0) {
                        String extracted = repPart.substring(idx + keyword.length())
                            .replaceAll("^[:\\s：]+", "")
                            .replaceAll("[0-9].*", "")  // 숫자 이후 제거
                            .trim();
                        if (!extracted.isEmpty() && info.representative == null) {
                            info.representative = extracted;
                        }
                    }
                }
            }
        }
        
        return info;
    }
    
    /**
     * 테스트 메인
     */
    public static void main(String[] args) {
        String modelsDir = "c:\\Users\\4250090\\Documents\\anaylsis\\OCR_proto\\java-ocr\\src\\main\\resources\\models";
        String imagePath = "c:\\Users\\4250090\\Documents\\anaylsis\\OCR_proto\\images\\A1577E-20260105-0001-110676306_1.jpg";
        
        if (args.length > 0) {
            imagePath = args[0];
        }
        
        System.out.println("============================================================");
        System.out.println("ONNX Runtime 직접 사용 - 한국어 OCR (사업자등록증)");
        System.out.println("============================================================");
        System.out.println("모델 경로: " + modelsDir);
        System.out.println("이미지: " + imagePath);
        System.out.println();
        
        try (KoreanOcrEngine engine = new KoreanOcrEngine(modelsDir)) {
            List<OcrResult> results = engine.recognize(imagePath);
            
            System.out.println("\n============================================================");
            System.out.println("전체 OCR 인식 결과");
            System.out.println("============================================================");
            
            if (results.isEmpty()) {
                System.out.println("인식된 텍스트가 없습니다.");
            } else {
                for (int i = 0; i < results.size(); i++) {
                    OcrResult r = results.get(i);
                    System.out.printf("%3d. %s%n", i + 1, r);
                }
                
                // 사업장 소재지만 추출
                System.out.println("\n============================================================");
                System.out.println("📍 사업장 소재지 추출 결과");
                System.out.println("============================================================");
                String address = extractAddress(results);
                if (address != null) {
                    System.out.println("주소: " + address);
                } else {
                    System.out.println("주소를 찾을 수 없습니다.");
                }
                
                // 전체 사업자등록증 정보 추출
                System.out.println("\n============================================================");
                System.out.println("📋 사업자등록증 전체 정보");
                System.out.println("============================================================");
                BusinessRegistrationInfo info = extractBusinessInfo(results);
                System.out.println(info);
            }
            
        } catch (Exception e) {
            System.err.println("ERROR: " + e.getMessage());
            e.printStackTrace();
        }
    }
}
