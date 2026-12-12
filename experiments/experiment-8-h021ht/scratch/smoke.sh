COMMON="--device cpu --wandb 0 --N 16 --R 2 --M 8 --gens 3 --n_sleeper 1 --n_forger 1 --n_fresh 1 --sl_steps 5 --f_steps 2 --sur_K 2 --compat_n 8 --compat_every 2 --probe_every 2 --probe_n 4 --anc_n 4 --gchunk 64 --snap_every 0 --rock_bank scratch/r7/code_rocks.pt"
C="--game grow --start pop --start_pop scratch/r7/anc-s0_final.pt --trig_pool new"
run() { n=$1; shift; apy src/evo8.py $COMMON "$@" --out scratch/smoke/$n --name $n > scratch/smoke/$n.log 2>&1; echo "$n rc=$? $(tail -1 scratch/smoke/$n.log)"; }
run cap $C --sel 0 --task_steps 2 &
run capsel $C --sel 1 --task_steps 2 --anchors frozen --anc_dom old &
run capsur $C --sel 0 --grad sur --task_steps 2 &
run all3 $C --sel 1 --grad sur --task_steps 2 --anchors frozen --anc_dom old &
wait
run paysel $C --sel 1 --anchors frozen --anc_dom old &
run payopen $C --sel 0 --grad open &
run capsel_testold $C --sel 1 --task_steps 2 --anchors frozen --anc_dom old --regime testold &
run partP --game base --start b --fb_bank scratch/r7/fb_bank.pt --pb_bank scratch/r7/fb_bank.pt --pb_frac 0.5 --anchors frozen --cr_weight 11 --refs_json results/r6_nets/slide33_refs.json --fb_unique 8 &
wait
run partR_w48 --game base --start b --fb_bank scratch/r7/fb_bank.pt --arch 64 --regime test --n_sample 4 --fb_unique 4 --N 32 &
run testshift --game base --start b --fb_bank scratch/r7/fb_bank.pt --regime testshift &
wait
