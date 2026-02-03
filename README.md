# Korean OCR Engine (Java)

사업자등록증에서 **사업장 소재지(주소)**를 추출하는 Java 기반 OCR 엔진입니다.

## 🚀 특징

- **Pure Java** - Python 의존성 없음
- **ONNX Runtime** 기반 - 빠른 추론 속도 (약 1초)
- **한국어 특화** - PaddleOCR 한국어 모델 (PP-OCRv5) 사용
- **사업자등록증 최적화** - 주소, 사업자번호, 상호명 자동 추출

## 📋 요구사항

- **Java 17+**
- **Maven 3.6+**

## 🛠️ 설치 및 빌드

```bash
# 1. 저장소 클론
git clone <repository-url>
cd java-ocr

# 2. 의존성 다운로드 및 빌드
mvn clean package -DskipTests

# 3. 의존성 JAR 복사 (실행용)
mvn dependency:copy-dependencies -DoutputDirectory=target/dependency
```

## 📦 프로젝트 구조

```
java-ocr/
├── pom.xml                          # Maven 빌드 설정
├── README.md
├── src/
│   └── main/
│       ├── java/
│       │   └── com/ocr/onnx/
│       │       └── KoreanOcrEngine.java    # 핵심 OCR 엔진
│       └── resources/
│           └── models/                      # ONNX 모델 파일
│               ├── ch_PP-OCRv4_det_infer.onnx       # 텍스트 검출 모델
│               ├── korean_PP-OCRv5_rec_mobile_infer_ir9.onnx  # 한국어 인식 모델
│               └── ppocrv5_korean_dict.txt          # 한국어 사전
└── target/                          # 빌드 결과물
```

## 🔧 사용법

### 1. 커맨드라인 실행

```bash
# 기본 테스트 이미지로 실행
java -cp "target/classes;target/dependency/*" com.ocr.onnx.KoreanOcrEngine

# 특정 이미지 지정
java -cp "target/classes;target/dependency/*" com.ocr.onnx.KoreanOcrEngine "path/to/image.jpg"
```

### 2. Java 코드에서 사용

```java
import com.ocr.onnx.KoreanOcrEngine;
import com.ocr.onnx.KoreanOcrEngine.OcrResult;
import com.ocr.onnx.KoreanOcrEngine.BusinessRegistrationInfo;

public class Example {
    public static void main(String[] args) throws Exception {
        String modelsDir = "src/main/resources/models";
        
        try (KoreanOcrEngine engine = new KoreanOcrEngine(modelsDir)) {
            // OCR 실행
            List<OcrResult> results = engine.recognize("사업자등록증.jpg");
            
            // 방법 1: 주소만 추출
            String address = KoreanOcrEngine.extractAddress(results);
            System.out.println("주소: " + address);
            
            // 방법 2: 전체 사업자등록증 정보 추출
            BusinessRegistrationInfo info = KoreanOcrEngine.extractBusinessInfo(results);
            System.out.println("주소: " + info.address);
            System.out.println("사업자번호: " + info.businessNumber);
            System.out.println("상호: " + info.companyName);
        }
    }
}
```

### 3. Spring Boot 서비스 예제

```java
@Service
public class OcrService {
    
    private final KoreanOcrEngine engine;
    
    @PostConstruct
    public void init() throws Exception {
        String modelsDir = "classpath:models"; // 또는 절대경로
        this.engine = new KoreanOcrEngine(modelsDir);
    }
    
    public String extractAddress(MultipartFile file) throws Exception {
        // 임시 파일로 저장
        Path tempFile = Files.createTempFile("ocr_", ".jpg");
        file.transferTo(tempFile.toFile());
        
        try {
            List<OcrResult> results = engine.recognize(tempFile.toString());
            return KoreanOcrEngine.extractAddress(results);
        } finally {
            Files.deleteIfExists(tempFile);
        }
    }
    
    @PreDestroy
    public void cleanup() throws Exception {
        if (engine != null) {
            engine.close();
        }
    }
}
```

## 📊 출력 예시

```
============================================================
📍 사업장 소재지 추출 결과
============================================================
주소: 서울특별시중구통일로2길16,5층순화동,에이아이에이타워

============================================================
📋 사업자등록증 전체 정보
============================================================
사업자등록증 정보:
  - 사업장소재지: 서울특별시중구통일로2길16,5층순화동,에이아이에이타워
  - 사업자등록번호: 297-86-03075
  - 상호/법인명: 에이아이에이프리미어파트너스주식회사
  - 대표자: 공태식
```

## ⚙️ 설정 옵션

### 모델 파일 경로 변경

```java
// 절대 경로 사용
KoreanOcrEngine engine = new KoreanOcrEngine("/opt/ocr/models");

// 상대 경로 사용
KoreanOcrEngine engine = new KoreanOcrEngine("./models");
```

### 필수 모델 파일

| 파일명 | 용도 | 크기 |
|--------|------|------|
| `ch_PP-OCRv4_det_infer.onnx` | 텍스트 영역 검출 | ~4.7MB |
| `korean_PP-OCRv5_rec_mobile_infer_ir9.onnx` | 한국어 텍스트 인식 | ~13.5MB |
| `ppocrv5_korean_dict.txt` | 한국어 문자 사전 | ~150KB |

## 🐛 문제 해결

### 1. ONNX Runtime DLL 오류

```
Error: ONNX Runtime DLL not found
```

**해결**: ONNX Runtime 1.20.0 버전 사용 (1.21+ 버전은 Windows에서 DLL 호환성 문제)

### 2. 모델 파일 없음 오류

```
FileNotFoundException: Detection 모델 파일을 찾을 수 없습니다
```

**해결**: `src/main/resources/models/` 디렉토리에 모델 파일이 있는지 확인

### 3. 한글 깨짐

```bash
# Windows에서 UTF-8 인코딩 설정
java -Dfile.encoding=UTF-8 -cp "..." com.ocr.onnx.KoreanOcrEngine
```

## 📝 의존성

```xml
<dependencies>
    <!-- ONNX Runtime -->
    <dependency>
        <groupId>com.microsoft.onnxruntime</groupId>
        <artifactId>onnxruntime</artifactId>
        <version>1.20.0</version>
    </dependency>
    
    <!-- OpenCV -->
    <dependency>
        <groupId>org.openpnp</groupId>
        <artifactId>opencv</artifactId>
        <version>4.9.0-0</version>
    </dependency>
</dependencies>
```

## 📄 라이선스

- OCR 모델: [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) - Apache 2.0
- ONNX Runtime: MIT License

## 🔗 참고

- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)
- [RapidOCR](https://github.com/RapidAI/RapidOCR)
- [ONNX Runtime Java](https://onnxruntime.ai/docs/get-started/with-java.html)
