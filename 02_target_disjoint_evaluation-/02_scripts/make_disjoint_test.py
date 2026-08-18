import pickle

ours   = pickle.load(open('data/dataset_split.pickle', 'rb'))
theirs = pickle.load(open('data/dataset_li.pickle', 'rb'))

# every protein the released weights were trained on
their_train_prot = set(theirs[theirs['dataset'] == 'training dataset']['protein'])

te = ours[ours['dataset'] == 'test dataset']
keep = ~te['protein'].isin(their_train_prot)

print(f"test rows      : {len(te)}")
print(f"proteins        : {te['protein'].nunique()}")
print(f"rows kept       : {keep.sum()}")
print(f"proteins kept   : {te[keep]['protein'].nunique()}")
print(f"positives kept  : {(te[keep]['label']=='positive').sum()}")
print(f"negatives kept  : {(te[keep]['label']=='negative').sum()}")

# rebuild the file with the filtered test set; train/val untouched
out = ours[ours['dataset'] != 'test dataset'].copy()
out = pickle.loads(pickle.dumps(out))
sub = te[keep].copy()
import pandas as pd
out = pd.concat([out, sub], ignore_index=True)

pickle.dump(out, open('data/dataset_split_disjoint.pickle', 'wb'))
print("\nwrote data/dataset_split_disjoint.pickle")
