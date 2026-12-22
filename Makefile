export OPENBLAS_NUM_THREADS := 3
export OMP_NUM_THREADS := 3
export MKL_NUM_THREADS := 3
.PHONY: verify data cache train predict controls reproduce
verify:
	python score.py
data:
	bash download.sh
	test -f raw/annotations.csv || Rscript export.R
	test -f artifacts/leakage.json || python inputs.py
	test -f artifacts/ring_counts.json || python context_features.py
cache: data
	test -f artifacts/cache.json || python cache.py
train: cache
	python train.py
predict: train
	test -f artifacts/invariant/screen_results.json || python invariant.py
	python invariant_latent.py dev
	python layer_transfer.py train
	python invariant_latent.py test
	python layer_transfer.py predict
controls: cache
	test -f artifacts/controls.json || python controls.py
reproduce: predict controls
	python score.py --recompute
