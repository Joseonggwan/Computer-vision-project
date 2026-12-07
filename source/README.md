# 차량 분류 프로젝트 소스 코드

`computer_vision_project.ipynb`는 Vehicle Detection Image Set을 이용한 차량·비차량 이미지 분류 실험 노트북입니다. Baseline CNN, ResNet18 Linear Probing, ResNet18 Fine-tuning의 데이터 준비, 학습, 평가, 혼동 행렬, 오분류 분석, Grad-CAM 코드를 담고 있습니다.

## 실행 전 준비

- Python 노트북 환경과 PyTorch, TorchVision, NumPy, Pillow, scikit-learn, Matplotlib, Seaborn, Pandas, PyArrow가 필요합니다.
- Kaggle CLI를 설치하고 Kaggle API 인증을 준비합니다. 노트북은 실행 중 API 토큰을 입력받으며, 토큰을 코드에 저장하지 않습니다.
- 데이터는 사용자 홈의 `Vehicle-Detection-Project/data/vehicle_dataset/data/` 아래에 `vehicles/`와 `non-vehicles/` 폴더로 둡니다. 노트북의 `PROJECT_DIR`을 다른 위치로 옮기면 데이터 경로도 맞춰 주세요.

노트북은 공개용 사본으로, 저장된 실행 출력은 제거했습니다. 실행하면 결과를 다시 생성합니다. 데이터셋과 학습된 체크포인트는 이 저장소에 포함하지 않았습니다.
