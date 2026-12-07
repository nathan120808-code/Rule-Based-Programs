You can run both programs in Kaggle, just input the following commands below

"""In cell 1 o your notebook, right below the preset code:
!python /kaggle/input/datasets/delacrust/rb-programs/main_hard.py --test /kaggle/input/datasets/delacrust/rb-programs/test_set2.json --out /kaggle/working/hard_preds.json

!python /kaggle/input/datasets/delacrust/rb-programs/main_induced.py --train /kaggle/input/datasets/delacrust/rb-programs/train_2.json --test /kaggle/input/datasets/delacrust/rb-programs/test_set2.json --compare /kaggle/working/hard_preds.json --out /kaggle/working/induced_preds.json --rules-out /kaggle/working/induced_rules.json (as per usual, if you'd like to add additional lines add them right after this point, include the strict file path - if its an output file like a the prediction jsons include the kaggle owrking file path, if its the database files include the kaggle input file paths)

!ls /kaggle/input

NOTE: Ensure main_hard, main_induced, test_set2, and train_2 are added as inputs - you can directly access my instance of both dependencies required to run either. Although I highly reccomend running this program in VSC since its where i mainly developed it.

DATASET : https://www.kaggle.com/datasets/elikplim/car-evaluation-data-set
DATABASE : https://www.kaggle.com/datasets/delacrust/rb-programs/settings

All key commands for local terminal in VSC (you can directly check all the commands nad they do with -h or view them directly in main() func for each program)

TO RUN INDUCED:
python DataInduced\main_induced.py --train DataInduced\train_2.json --test DataInduced\test_set_2.json

TO COMPARE FIDELITY:
python DataInduced\main_induced.py --train DataInduced\train_2.json --test DataInduced\test_set_2.json --compare hard_preds.json

TO RUN HARD CODED:
python Hardcoded\main_hard.py --test Hardcoded\test_set2.json
