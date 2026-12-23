import os
import json
from small_utils import read_yaml
from pathlib import Path
from ultralytics import RTDETR



def main():
    model = RTDETR(model_path)
    # 在对应数据集的测试集上评估
    metrics = model.val(data=f"data/{dataset_name}.yaml", split="test", imgsz=640, device=gpu_id)
    return metrics.box.map50
    


if __name__ == "__main__":
    print("PID:",os.getpid())
    config = read_yaml("config.yaml")
    exp_data_root = Path(config["exp_data_dir"])
    inject_ratio = 0.1
    gpu_id = 1

    dataset_name_list = ["voc","kitti","visdrone"]
    method_name_list = ["ours","datactive","objectlab","deepgini","entropy","margin","loss"]
    repeat_ids = list(range(1,11))

    _myresult = {}
    for dataset_name in dataset_name_list:
        _myresult[dataset_name] = {}
        for method_name in method_name_list:
            _myresult[dataset_name][method_name] = {}
            for repeat_id in repeat_ids:
                model_path = exp_data_root / "retrained_models" / method_name / dataset_name / "rtdetr" / str(inject_ratio) / f"repeat_{repeat_id}" / "weights" / "best.pt"
                map50 = main()
                _myresult[dataset_name][method_name][repeat_id] = map50
                print(f"{dataset_name}|{method_name}|{repeat_id}|完成")
    with open("map0.5_eval.json", "w", encoding="utf-8") as f:
        json.dump(_myresult, f, ensure_ascii=False, indent=4)
    print("全部结束，结果保存在:map0.5_eval.json")
    
