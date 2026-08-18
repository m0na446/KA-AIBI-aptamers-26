#!/bin/bash
# Inspect the AptaTrans repo so the training script can be written against the
# actual API rather than guessed at. Run from inside the cloned repo.
#
#   cd $WORK/AptaTrans && bash inspect_repo.sh > repo_inspection.txt 2>&1

echo "############ 1. REPO LAYOUT ############"
find . -maxdepth 2 -type f \( -name "*.py" -o -name "*.md" -o -name "*.txt" -o -name "*.yml" \) \
     -not -path "./.git/*" | sort

echo
echo "############ 2. DIRECTORY SIZES ############"
du -sh */ 2>/dev/null | sort -h

echo
echo "############ 3. WHAT'S IN data/ ############"
ls -la data/ 2>/dev/null || echo "no data/ directory — the Google Drive files may not be downloaded yet"

echo
echo "############ 4. PRETRAINED WEIGHTS ############"
find . -name "*.pt" -o -name "*.pth" -o -name "*.ckpt" -o -name "*.bin" 2>/dev/null | \
    grep -v ".git" | while read f; do
    echo "$(du -h "$f" | cut -f1)  $f"
done

echo
echo "############ 5. README ############"
head -120 README.md 2>/dev/null

echo
echo "############ 6. CLASSES AND FUNCTIONS ############"
grep -rn "^class \|^    def \|^def " --include="*.py" . | grep -v ".git" | head -80

echo
echo "############ 7. get_dataset — how the split column is read ############"
grep -rn -A 30 "def get_dataset" --include="*.py" . | head -60

echo
echo "############ 8. CHECKPOINT SELECTION — the code that must change ############"
echo "--- looking for saves conditioned on a metric ---"
grep -rn -B 5 -A 5 "torch.save" --include="*.py" . | head -80
echo
echo "--- best-score tracking ---"
grep -rn -i "best_\|best score\|best_auc\|best_loss" --include="*.py" . | head -40

echo
echo "############ 9. WHERE TEST DATA IS USED DURING TRAINING ############"
grep -rn -i "test" --include="*.py" . | grep -v "#" | head -50

echo
echo "############ 10. THE FINE-TUNING ENTRY POINT ############"
grep -rn -A 40 "def train\b\|def fine_tune\|def finetune" --include="*.py" . | head -100

echo
echo "############ 11. PIPELINE CONSTRUCTOR ############"
grep -rn -A 30 "class AptaTransPipeline" --include="*.py" . | head -60

echo
echo "############ 12. HARDCODED PATHS ############"
grep -rn "\.pickle\|\.csv\|\.pt'\|\.pt\"\|/data/\|'data\|\"data" --include="*.py" . | head -40

echo
echo "############ 13. REQUIREMENTS ############"
cat requirements.txt 2>/dev/null || echo "no requirements.txt"

echo
echo "############ 14. EXAMPLE USAGE ############"
ls *.ipynb 2>/dev/null
grep -rn "AptaTransPipeline(" --include="*.py" --include="*.ipynb" . | head -20

echo
echo "############ DONE ############"
