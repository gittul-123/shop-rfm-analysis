# 쇼핑몰 단골 찾기: RFM 고객 분석

## 프로젝트 개요
온라인 쇼핑몰 거래 데이터로 고객을 RFM(최근성, 빈도, 금액)으로 나누고, 단골(VIP) 고객과 이탈 위험 고객을 찾는다. 분석 코드는 `src/pipeline.py`의 `DataAnalyzer` 클래스에 있고, 결과와 해석은 `notebooks/analysis_report.ipynb`에 있다.

## 데이터 설명
- **거래 데이터**: UCI Online Retail II (1,067,371행, 8개 컬럼, CC BY 4.0). 출처: UCI Machine Learning Repository
- **이미지 데이터**: Fashion-MNIST 학습 이미지 (MIT 라이선스). 상품 코드(StockCode)마다 **무작위로** 붙인 실습용 데이터라서 실제 상품 이미지와 관계가 없다. 이미지 특징(img_mean, img_std)으로는 결론을 내리지 않았다.
- 주요 컬럼: Invoice, StockCode, Description, Quantity, InvoiceDate, Price, Customer ID, Country

## 비즈니스 인사이트

### 1. VIP 이탈 방지
- (근거) VIP는 고객의 25.2%(1,482명)이지만 매출의 69.3%를 차지한다.
- (실행) VIP의 마지막 구매 후 경과일이 커지면 전용 쿠폰과 안내를 보낸다.
- (검증) 다음 기간에 VIP 중 Recency가 커진 고객 비율이 줄었는지 확인한다.

### 2. Churned 고객 재구매 유도
- (근거) Churned는 1,523명(25.9%)이지만 매출은 3.8%이고 평균 마지막 구매가 459일 전이다.
- (실행) 비용이 낮은 이메일 쿠폰만 보낸다.
- (검증) 고객을 무작위로 쿠폰 그룹과 대조군으로 나누고 같은 기간의 재구매율을 비교한다. 같은 시기를 비교해 11월 효과와 쿠폰 효과를 구분한다.

### 3. 11월 성수기 대비
- (근거) 월별 매출은 2011년 11월(1,509,496)과 2010년 11월(1,470,272)이 가장 높고, 각각 10월보다 30.7%, 26.2% 많다. (2011년 12월은 일부만 있어 제외)
- (실행) 10월부터 재고와 광고를 준비한다.
- (검증) 다음 11월에 재고 부족 없이 매출이 유지되는지 확인한다. 2년치 데이터라서 계절성은 "그렇게 보인다" 정도로 해석한다.

## 한계
- 상관관계는 인과관계가 아니다.
- Monetary는 일부 고객의 금액이 커서 치우친 분포라 상관계수가 영향을 받을 수 있다.
- Pillow는 matplotlib이 자동으로 설치하는 의존 패키지이며, 코드에서 직접 사용하지 않았다.

## 실행 방법

Python 3.12에서 개발하고 실행을 확인했다.

1. 가상환경 만들기와 활성화
   ```bash
   python -m venv .venv
   ```
   - Mac: `source .venv/bin/activate`
   - Windows: `.venv\Scripts\activate`

2. 패키지 설치
   ```bash
   pip install -r requirements.txt
   ```

3. 데이터 준비: `data/` 폴더를 만들고 아래 3개 파일을 넣는다. (`data/`는 저장소에 올라가지 않는다.)
   - `online_retail_II-1.csv`
   - `online_retail_II-2.csv`
   - `train-images-idx3-ubyte.gz`

4. 노트북 실행: VS Code에서 `notebooks/analysis_report.ipynb`를 열고, 커널을 `.venv`로 선택한 뒤 처음부터 전체 실행(Run All)한다.