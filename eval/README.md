# 분류 정확도 평가 (eval)

배포된 `POST /feedback/analyze` 에 검증 예문 60개를 보내 `category` 정확도를 측정한다.

- `validation_60.json` : 검증 60개(유형별 15). 요청에는 **텍스트만** 보내고 정답은 채점에만 사용.
- `representative_100.json` : 대표 예문 100개(유형별 25). 유사도 기반(E5) 방식 비교용, 이 스크립트에서는 미사용.
- 데이터는 과제용 **가상(합성) 피드백**이며 욕설·말투 혼합. 대표 예문의 말 바꾸기가 56개라 **정확도는 초기 동작 검증용**이고 일반화 성능이 아님.

## 실행
```
# Lambda 직접 호출 (AWS 자격 증명 필요)
python eval/eval_validation.py --lambda <추론 Lambda 이름> --region ap-northeast-2

# API Gateway 경유
python eval/eval_validation.py --url https://<id>.execute-api.ap-northeast-2.amazonaws.com/<stage> --token <JWT>

# 스크립트 점검용 (네트워크 없음, 항상 other 예측)
python eval/eval_validation.py --mock
```
- 첫 요청은 워밍업(점수 제외)이며 cold start 시간이 출력된다.
- 출력: accuracy, 유형별 P/R/F1, macro-F1, 혼동 행렬, 오분류 목록, 지연시간(median/p95/max).
- 결과는 `eval/results_<tag>.json` 으로 저장 → 보고서 증거로 사용.
- 60건이 DynamoDB에 저장된다(요청마다 새 UUID v4). 데모 데이터에 섞이면 삭제할 것.
- 의존성: 표준 라이브러리 + (`--lambda` 사용 시) boto3.
