package com.ocr;

import com.benjaminwan.ocrlibrary.OcrResult;
import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.opencsv.CSVReader;
import com.opencsv.exceptions.CsvException;
import io.github.mymonstercat.Model;
import io.github.mymonstercat.ocr.InferenceEngine;
import io.github.mymonstercat.ocr.config.ParamConfig;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.*;
import java.util.regex.*;
import java.util.stream.Collectors;

/**
 * B2B 사업자등록증/고유번호증 OCR 처리기
 * RapidOCR-Java 기반
 */
public class B2BOcrProcessor {

    private static final Logger logger = LoggerFactory.getLogger(B2BOcrProcessor.class);
    private static final Gson gson = new GsonBuilder().setPrettyPrinting().create();

    // 설정
    private final Path baseDir;
    private final Path rawCsvPath;
    private final Path imageFolder;
    private final Path outputFile;
    private final Path outputFileFailed;

    // 주소 추출 패턴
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

    private InferenceEngine ocrEngine;

    public B2BOcrProcessor(String baseDirPath) {
        this.baseDir = Paths.get(baseDirPath);
        this.rawCsvPath = baseDir.resolve("B2B_RAW_DATA.csv");
        this.imageFolder = baseDir.resolve("images");
        this.outputFile = baseDir.resolve("ocr_results_rapidocr.json");
        this.outputFileFailed = baseDir.resolve("ocr_results_rapidocr_failed.json");
    }

    public void initialize() {
        logger.info("RapidOCR 엔진 초기화 중...");
        ParamConfig config = ParamConfig.getDefaultConfig();
        config.setDoAngle(true);
        config.setMostAngle(true);
        this.ocrEngine = InferenceEngine.getInstance(Model.ONNX_PPOCR_V3);
        logger.info("RapidOCR 엔진 초기화 완료");
    }

    public static void main(String[] args) {
        String baseDir = args.length > 0 ? args[0] : System.getProperty("user.dir");

        // 상위 디렉토리로 조정 (java-ocr 폴더에서 실행시)
        Path basePath = Paths.get(baseDir);
        if (basePath.getFileName().toString().equals("java-ocr")) {
            baseDir = basePath.getParent().toString();
        }

        logger.info("=" .repeat(80));
        logger.info("B2B 사업자등록증/고유번호증 OCR 파이프라인 (RapidOCR-Java 버전)");
        logger.info("=" .repeat(80));

        B2BOcrProcessor processor = new B2BOcrProcessor(baseDir);

        try {
            processor.initialize();
            processor.process();
        } catch (Exception e) {
            logger.error("실행 오류: ", e);
            System.exit(1);
        }
    }

    public void process() throws IOException, CsvException {
        logger.info("CSV 파일: {}", rawCsvPath);
        logger.info("이미지 폴더: {}", imageFolder);
        logger.info("결과 저장: {}", outputFile);

        // CSV 로드
        List<Map<String, String>> records = loadCsv();
        logger.info("CSV 레코드 수: {}", records.size());

        // 키별 그룹화
        Map<String, GroupData> byKey = groupByKey(records);
        logger.info("총 {} 개 키", byKey.size());

        // 기존 결과 로드 (이어하기)
        List<OcrResultItem> outputResults = loadExistingResults();
        Set<String> doneSet = outputResults.stream()
                .filter(r -> r.key != null && r.filename != null)
                .map(r -> r.key + "|" + r.filename)
                .collect(Collectors.toSet());

        if (!outputResults.isEmpty()) {
            logger.info("기존 결과 로드: {}건, 이어하기 모드", outputResults.size());
        }

        // 이미지 폴더의 파일 처리
        List<String> keys = new ArrayList<>(byKey.keySet());
        int keyIndex = 0;

        for (String key : keys) {
            keyIndex++;
            GroupData group = byKey.get(key);
            logger.info("[{}/{}] 키: {} (파일 {}개)", keyIndex, keys.size(), key, group.files.size());

            for (FileInfo fileInfo : group.files) {
                String filename = buildFilename(key, fileInfo.seq);
                Path imagePath = findImageFile(key, fileInfo.seq);

                if (imagePath == null) {
                    logger.warn("  이미지 파일을 찾을 수 없음: {}", filename);
                    continue;
                }

                String actualFilename = imagePath.getFileName().toString();

                if (doneSet.contains(key + "|" + actualFilename)) {
                    logger.info("  (이미 처리됨, 건너뜀)");
                    continue;
                }

                doneSet.add(key + "|" + actualFilename);

                OcrResultItem result = processFile(imagePath, actualFilename, group);
                outputResults.add(result);
                saveResults(outputResults);

                // 짧은 대기 (CPU 부하 방지)
                try {
                    Thread.sleep(100);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
            }
        }

        // 최종 통계
        long success = outputResults.stream().filter(r -> "success".equals(r.status)).count();
        long failed = outputResults.size() - success;

        logger.info("");
        logger.info("=" .repeat(80));
        logger.info("배치 처리 완료");
        logger.info("=" .repeat(80));
        logger.info("파일 수: {}, OCR 성공: {}, 실패: {}", outputResults.size(), success, failed);
        logger.info("결과 저장: {}", outputFile);

        // 주소 추출 요약
        long withAddress = outputResults.stream()
                .filter(r -> "success".equals(r.status) && (r.hqAddress != null || r.bsAddress != null))
                .count();
        logger.info("주소 추출 성공: {}건", withAddress);
    }

    private OcrResultItem processFile(Path imagePath, String filename, GroupData group) {
        logger.info("  처리 중: {}", filename);

        OcrResultItem result = new OcrResultItem();
        result.key = group.key;
        result.branchCode = group.branchCode;
        result.branchName = group.branchName;
        result.b2bQuoteNumber = group.b2bQuoteNumber;
        result.customerNumber = group.customerNumber;
        result.progressStatus = group.progressStatus;
        result.filename = filename;
        result.filepath = imagePath.toString();
        result.processedAt = LocalDateTime.now().format(DateTimeFormatter.ISO_DATE_TIME);

        try {
            // OCR 실행
            logger.info("  🔍 RapidOCR 실행 중...");
            OcrResult ocrResult = ocrEngine.runOcr(imagePath.toString());

            if (ocrResult == null || ocrResult.getStrRes() == null || ocrResult.getStrRes().isEmpty()) {
                result.status = "error";
                result.error = "OCR 결과 없음";
                logger.warn("  ❌ OCR 실패: 결과 없음");
                return result;
            }

            String ocrText = ocrResult.getStrRes();
            List<String> textLines = Arrays.asList(ocrText.split("\n"));

            // 주소 추출
            AddressResult addressResult = extractAddressFromText(textLines);

            result.status = "success";
            result.hqAddress = addressResult.hqAddress;
            result.bsAddress = addressResult.bsAddress;
            result.allAddresses = addressResult.allAddresses;
            result.rawText = ocrText;

            logger.info("  ✅ OCR 성공");
            logger.info("     본점 소재지: {}", addressResult.hqAddress != null ? addressResult.hqAddress : "N/A");
            logger.info("     사업장 소재지: {}", addressResult.bsAddress != null ? addressResult.bsAddress : "N/A");
            logger.info("     발견된 주소: {}개", addressResult.allAddresses.size());

        } catch (Exception e) {
            result.status = "error";
            result.error = e.getMessage();
            logger.error("  ❌ OCR 실패: {}", e.getMessage());
        }

        return result;
    }

    private AddressResult extractAddressFromText(List<String> texts) {
        String fullText = String.join("\n", texts);
        AddressResult result = new AddressResult();

        // 1. "본점 소재지" / "사업장 소재지" 라벨 찾기
        for (int i = 0; i < texts.size(); i++) {
            String line = texts.get(i);

            if (line.contains("본점") && line.contains("소재지")) {
                if (i + 1 < texts.size()) {
                    result.hqAddress = cleanAddress(texts.get(i + 1));
                }
            }

            if (line.contains("사업장") && line.contains("소재지")) {
                if (i + 1 < texts.size()) {
                    result.bsAddress = cleanAddress(texts.get(i + 1));
                }
            }

            if (result.bsAddress == null && line.contains("소재지") && !line.contains("본점") && !line.contains("사업장")) {
                if (i + 1 < texts.size()) {
                    result.bsAddress = cleanAddress(texts.get(i + 1));
                }
            }
        }

        // 2. 정규표현식으로 모든 주소 패턴 찾기
        Set<String> allAddresses = new LinkedHashSet<>();

        Matcher roadMatcher = ROAD_ADDRESS_PATTERN.matcher(fullText);
        while (roadMatcher.find()) {
            allAddresses.add(cleanAddress(roadMatcher.group()));
        }

        Matcher jibunMatcher = JIBUN_ADDRESS_PATTERN.matcher(fullText);
        while (jibunMatcher.find()) {
            allAddresses.add(cleanAddress(jibunMatcher.group()));
        }

        result.allAddresses = new ArrayList<>(allAddresses);

        // 3. 라벨로 찾지 못한 경우, 발견된 주소 중에서 할당
        if (result.hqAddress == null && !result.allAddresses.isEmpty()) {
            result.hqAddress = result.allAddresses.get(0);
        }
        if (result.bsAddress == null && result.allAddresses.size() > 1) {
            result.bsAddress = result.allAddresses.get(1);
        } else if (result.bsAddress == null && !result.allAddresses.isEmpty()) {
            result.bsAddress = result.allAddresses.get(0);
        }

        return result;
    }

    private String cleanAddress(String addr) {
        if (addr == null) return null;
        return addr
                .replaceAll("[\\n\\r\\t]", " ")
                .replaceAll("\\s+", " ")
                .replaceAll("^[:\\-\\s]+", "")
                .replaceAll("[:\\-\\s]+$", "")
                .trim();
    }

    private List<Map<String, String>> loadCsv() throws IOException, CsvException {
        List<Map<String, String>> records = new ArrayList<>();

        try (CSVReader reader = new CSVReader(new InputStreamReader(
                new FileInputStream(rawCsvPath.toFile()), StandardCharsets.UTF_8))) {

            List<String[]> allRows = reader.readAll();
            if (allRows.isEmpty()) return records;

            // BOM 제거
            String[] headers = allRows.get(0);
            if (headers.length > 0 && headers[0].startsWith("\uFEFF")) {
                headers[0] = headers[0].substring(1);
            }

            for (int i = 1; i < allRows.size(); i++) {
                String[] row = allRows.get(i);
                Map<String, String> record = new HashMap<>();
                for (int j = 0; j < headers.length && j < row.length; j++) {
                    record.put(headers[j].trim(), row[j] != null ? row[j].trim() : "");
                }
                records.add(record);
            }
        }

        return records;
    }

    private Map<String, GroupData> groupByKey(List<Map<String, String>> records) {
        Map<String, GroupData> byKey = new LinkedHashMap<>();

        for (Map<String, String> r : records) {
            String url = r.getOrDefault("첨부파일", "").trim();
            if (url.isEmpty()) continue;

            String branchCode = r.getOrDefault("지점코드", "");
            String b2bQuoteNumber = r.getOrDefault("B2B견적번호", "");
            String customerNumber = r.getOrDefault("고객번호", "");
            String key = branchCode + "-" + b2bQuoteNumber + "-" + customerNumber;

            byKey.computeIfAbsent(key, k -> {
                GroupData group = new GroupData();
                group.key = key;
                group.branchCode = branchCode;
                group.branchName = r.getOrDefault("지점명", "");
                group.b2bQuoteNumber = b2bQuoteNumber;
                group.customerNumber = customerNumber;
                group.progressStatus = r.getOrDefault("진행상태", "");
                group.files = new ArrayList<>();
                return group;
            });

            FileInfo fileInfo = new FileInfo();
            fileInfo.seq = r.getOrDefault("파일순번", String.valueOf(byKey.get(key).files.size() + 1));
            fileInfo.url = url;
            byKey.get(key).files.add(fileInfo);
        }

        return byKey;
    }

    private String buildFilename(String key, String seq) {
        String safeKey = key.replaceAll("[/\\\\?*:|\"<>]", "_");
        // seq가 00001 형식이면 1로 변환
        String normalizedSeq = seq;
        try {
            normalizedSeq = String.valueOf(Integer.parseInt(seq));
        } catch (NumberFormatException e) {
            // 숫자가 아니면 그대로 사용
        }
        return safeKey + "_" + normalizedSeq;
    }

    private Path findImageFile(String key, String seq) throws IOException {
        String safeKey = key.replaceAll("[/\\\\?*:|\"<>]", "_");
        
        // seq가 00001 형식이면 1로 변환
        String normalizedSeq = seq;
        try {
            normalizedSeq = String.valueOf(Integer.parseInt(seq));
        } catch (NumberFormatException e) {
            // 숫자가 아니면 그대로 사용
        }
        String prefix = safeKey + "_" + normalizedSeq;

        if (!Files.exists(imageFolder)) return null;

        try (var stream = Files.list(imageFolder)) {
            return stream
                    .filter(p -> p.getFileName().toString().startsWith(prefix))
                    .findFirst()
                    .orElse(null);
        }
    }

    private List<OcrResultItem> loadExistingResults() {
        if (!Files.exists(outputFile)) {
            return new ArrayList<>();
        }

        try (Reader reader = new InputStreamReader(
                new FileInputStream(outputFile.toFile()), StandardCharsets.UTF_8)) {
            OcrResultItem[] items = gson.fromJson(reader, OcrResultItem[].class);
            return items != null ? new ArrayList<>(Arrays.asList(items)) : new ArrayList<>();
        } catch (Exception e) {
            logger.warn("기존 결과 파일 로드 실패: {}", e.getMessage());
            return new ArrayList<>();
        }
    }

    private void saveResults(List<OcrResultItem> results) throws IOException {
        // 전체 결과 저장
        try (Writer writer = new OutputStreamWriter(
                new FileOutputStream(outputFile.toFile()), StandardCharsets.UTF_8)) {
            gson.toJson(results, writer);
        }

        // 실패 케이스만 저장
        List<OcrResultItem> failedOnly = results.stream()
                .filter(r -> "error".equals(r.status))
                .collect(Collectors.toList());

        try (Writer writer = new OutputStreamWriter(
                new FileOutputStream(outputFileFailed.toFile()), StandardCharsets.UTF_8)) {
            gson.toJson(failedOnly, writer);
        }
    }

    // 데이터 클래스들
    static class GroupData {
        String key;
        String branchCode;
        String branchName;
        String b2bQuoteNumber;
        String customerNumber;
        String progressStatus;
        List<FileInfo> files;
    }

    static class FileInfo {
        String seq;
        String url;
    }

    static class AddressResult {
        String hqAddress;
        String bsAddress;
        List<String> allAddresses = new ArrayList<>();
    }

    static class OcrResultItem {
        String key;
        String branchCode;      // 지점코드
        String branchName;      // 지점명
        String b2bQuoteNumber;  // B2B견적번호
        String customerNumber;  // 고객번호
        String progressStatus;  // 진행상태
        String status;
        String filename;
        String filepath;
        String processedAt;
        String hqAddress;       // 본점 소재지
        String bsAddress;       // 사업장 소재지
        List<String> allAddresses;
        String rawText;
        String error;
    }
}
