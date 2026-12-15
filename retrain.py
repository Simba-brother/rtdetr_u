
import os
from ultralytics import RTDETR
from small_utils import label_replace,read_yaml
from pathlib import Path

# from ultralytics.nn.modules.head
# from ultralytics.models.rtdetr.predict

def main():
    # 从注入故障训练得到的检查点加载权重做重训练
    model = RTDETR(resume_model_pt)
    # 替换标签
    label_replace(dataset_name,train_labels_dir,val_labels_dir)


    results = model.train(data=f"data/{dataset_name}.yaml",epochs=retrain_epoch,imgsz=640,batch=batch_size,device=device_ids,
                        save_period=-1,
                        amp=False,
                        project=str(output_dir.parent),
                        name=output_dir.name,
                        exist_ok=True)

    # 仅保留在 val 上表现最好的 best.pt，删除 last.pt
    if model.trainer.last.exists():
        model.trainer.last.unlink()
        print(f"已删除 {model.trainer.last}，仅保留 best.pt: {model.trainer.best}")
    print(f"重训练模型保存在 {output_dir}")


if __name__ == "__main__":
    print("PID:",os.getpid())
    config = read_yaml("config.yaml")
    exp_data_root = Path(config["exp_data_dir"])
    inject_ratio = 0.1
    retrain_epoch = 25
    device_ids = [0] 
    method_name_list = ["datactive","objectlab","deepgini","entropy","margin","loss"] # ["ours","datactive","objectlab","deepgini","entropy","margin","loss"]
    dataset_name_list = ["voc","kitti","visdrone"]
    repeat_ids = list(range(2,11))
    
    for method_name in method_name_list:
        for dataset_name in dataset_name_list:
            if dataset_name == "visdrone":
                batch_size = 16
            else:
                batch_size = 64
            for repeat_id in repeat_ids:
                
                resume_model_pt = exp_data_root / "models" / dataset_name.lower() / "rtdetr" / "fault_train" / str(inject_ratio) / f"repeat_{repeat_id}" / "weights" / "epoch49.pt"
                if method_name == "datactive":
                    repair_root = exp_data_root / "repair" / "datactive" / dataset_name / f"{inject_ratio}_repeat" / f"repeat_{repeat_id}" / "yolo_format"
                else:
                    repair_root = exp_data_root / "repair" / method_name / dataset_name / "rtdetr" / f"{inject_ratio}_repeat" / f"repeat_{repeat_id}" / "yolo_format"

                train_labels_dir = repair_root / "labels_train"
                val_labels_dir = repair_root / "labels_val"
                output_dir = exp_data_root / "retrained_models" / method_name / dataset_name / "rtdetr" / str(inject_ratio) / f"repeat_{repeat_id}"
                main()
                print(f"{method_name}|{dataset_name}|{repeat_id}|retrain完成")
