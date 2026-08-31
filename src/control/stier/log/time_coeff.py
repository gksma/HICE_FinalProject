import pandas as pd
import numpy as np
import argparse
import sys

def compute_time_constant(df, dt=1/16):
    """
    데이터프레임 df에서 'car.cmd_steer'의 스텝 입력을 찾아,
    스텝 응답 곡선으로부터 1차 시스템의 시간상수 T를 추정합니다.
    
    dt: 각 샘플 사이의 시간 간격 (초)
    """
    # 'car.cmd_steer'의 변화(스텝 입력)가 있는 인덱스 추출
    step_indices = df.index[df['car.cmd_steer'].diff() != 0].tolist()
    if not step_indices:
        print("스텝 입력이 감지되지 않았습니다.")
        return []
    
    time_constants = []
    
    for step_idx in step_indices:
        # 첫 번째 데이터에서는 스텝 전 정보가 없으므로 건너뜁니다.
        if step_idx == 0:
            continue
        
        # 스텝 직전의 명령값과 스텝 후의 명령값
        initial_cmd = df.loc[step_idx - 1, 'car.cmd_steer']
        final_cmd = df.loc[step_idx, 'car.cmd_steer']
        
        # 스텝 직전의 피드백 값을 초기값으로 사용
        initial_feedback = df.loc[step_idx - 1, 'car.feedback_steer']
        
        # 스텝 이후, 다음 스텝 이벤트 전까지 혹은 데이터 끝까지를 대상으로 안정 상태 구간을 선정
        next_steps = [idx for idx in step_indices if idx > step_idx]
        end_idx = next_steps[0] if next_steps else len(df)
        window = df.loc[step_idx:end_idx, 'car.feedback_steer']
        # 마지막 5개의 값(또는 가능한 전체 값)의 평균을 최종 피드백으로 산출
        final_feedback = window.tail(5).mean() if len(window) >= 5 else window.mean()
        
        # 1차 시스템 응답식에 따라 threshold = initial + 0.632*(final - initial)
        threshold = initial_feedback + 0.632 * (final_feedback - initial_feedback)
        
        # 스텝 입력 이후 언제 feedback이 threshold에 도달하는지 찾기
        reached_idx = None
        for idx in range(step_idx, end_idx):
            current_feedback = df.loc[idx, 'car.feedback_steer']
            # 상승하는 스텝인지 하강하는 스텝인지에 따라 조건 확인
            if final_feedback > initial_feedback:
                if current_feedback >= threshold:
                    reached_idx = idx
                    break
            else:
                if current_feedback <= threshold:
                    reached_idx = idx
                    break
        
        if reached_idx is None:
            print(f"인덱스 {step_idx}에서 threshold에 도달하지 못했습니다.")
            continue
        
        # 스텝 전 마지막 시점을 기준으로 한 시간 차이로 T 추정 (샘플 차이 * dt)
        T_estimated = (reached_idx - (step_idx - 1)) * dt
        time_constants.append(T_estimated)
        print(f"스텝 입력: {initial_cmd} -> {final_cmd}, 추정된 T = {T_estimated:.4f} 초")
        
    return time_constants

def main():
    # 커맨드라인 인자로 입력 파일 경로를 받습니다.
    """
    parser = argparse.ArgumentParser(description="조향 데이터로부터 1차 지연 모델의 시간상수 T를 추정합니다.")
    parser.add_argument("input_file", help="입력 데이터 파일 경로 (예: 0305_2331.txt)")
    args = parser.parse_args()
    
    
    # 파일 읽기: 파일은 탭 구분자(\t)를 사용한다고 가정합니다.
    try:
        df = pd.read_csv(args.input_file, sep="\t")
    except Exception as e:
        print(f"파일 읽기 오류: {e}")
        sys.exit(1)
    """

    # 파일 읽기: 파일은 탭 구분자(\t)를 사용한다고 가정합니다.

    input_file = "0305_2348.txt"
    try:
        df = pd.read_csv(input_file, sep="\t")
    except Exception as e:
        print(f"파일 읽기 오류: {e}")
        sys.exit(1)
    
    # 필요한 컬럼 확인
    required_columns = ['car.cmd_steer', 'car.feedback_steer']
    for col in required_columns:
        if col not in df.columns:
            print(f"필요한 컬럼이 없습니다: {col}")
            sys.exit(1)
    
    dt = 1/16  # 각 샘플 사이의 시간 간격 (초)
    time_constants = compute_time_constant(df, dt=dt)
    
    if time_constants:
        avg_T = np.mean(time_constants)
        print(f"\n추정된 시간상수 T의 평균값: {avg_T:.4f} 초")
    else:
        print("유효한 시간상수 T 추정값이 없습니다.")

if __name__ == "__main__":
    main()
