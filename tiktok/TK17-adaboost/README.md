# TK17 AdaBoost: Equipment Failure

Find our GitHub repository in our bio - dataset TK17 is in the tiktok folder, try the code yourself.

1,000 synthetic machines. Answer failure: 1 = failed, 0 = kept working.
All data is **synthetic** with a fixed seed. It does not describe real people.

## Files
- `TK17_equipment_failure.csv` - the dataset, exactly as shown in the video
- `TK17_adaboost_equipment_failure.py` - the same beginner Python code as the video

## Columns
- `temperature_c` - temperature in Celsius
- `vibration_mm_s` - vibration in mm per second
- `machine_age_months` - machine age in months
- `load_percent` - load percent
- `days_since_maintenance` - days since maintenance
- `failure` - answer: 1 failed, 0 kept working

## Run it
```bash
pip install -r ../../requirements.txt
cd tiktok/TK17-adaboost
python TK17_adaboost_equipment_failure.py
```

Expected result: Accuracy: 0.784 (about 78 of 100 correct); failures caught 42 of 77.
