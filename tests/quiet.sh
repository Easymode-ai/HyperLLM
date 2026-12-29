# waits until the graphics card has been nearly free for 6 seconds (at most $1 s)
n=0;for i in $(seq 1 ${1:-60});do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits);if [ $u -lt 1500 ];then n=$((n+1));else n=0;fi;[ $n -ge 6 ]&&break;sleep 1;done;echo "card: $u MiB in use"
