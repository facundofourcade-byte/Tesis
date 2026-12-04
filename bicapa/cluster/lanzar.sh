#!/bin/bash
# ./lanzar.sh                 congela parametros.json (run_By.py --preparar), lanza los pozos (una tarea por Nv) y
#                             despues todos los tripletes, que arrancan recien cuando terminaron los pozos
# ./lanzar.sh <indices>       relanza solo esos tripletes, sin preparar (los pozos ya tienen que estar)
#                             (ej: ./lanzar.sh 0   o   ./lanzar.sh 3,7,10-12)
# ./lanzar.sh pozos [indices] relanza solo los pozos (todos los Nv, o esos indices de "nvs" en parametros.json)
set -e
cd "$(dirname "$0")"
MAX_SIMULT=10            # placas en uso a la vez
TIEMPO_POZOS=00:30:00   # limite de cada tarea de pozos (una sola minimizacion)

source ~/venvs/gl/bin/activate
[ -x ./minimizador ] || { echo "Falta ./minimizador: compilar primero"; exit 1; }
mkdir -p logs

contar() { python -c "import json; print(len(json.load(open('parametros.json'))['$1']))"; }
pozos() { sbatch --parsable --array="$1%${MAX_SIMULT}" --time="$TIEMPO_POZOS" --job-name=pozos \
              --output=logs/pozos_%a_%A.out job_array.sh --pozos | cut -d';' -f1; }

if [ -z "$1" ]; then
    python run_By.py --preparar
    JP=$(pozos "0-$(( $(contar nvs) - 1 ))")
    echo "Pozos: job $JP"
    JT=$(sbatch --parsable --dependency=afterany:"$JP" --array="0-$(( $(contar tareas) - 1 ))%${MAX_SIMULT}" \
              job_array.sh | cut -d';' -f1)
    echo "Tripletes: job $JT, arranca cuando termine el $JP"
elif [ "$1" = "pozos" ]; then
    [ -f parametros.json ] || { echo "No hay parametros.json: correr ./lanzar.sh sin argumentos"; exit 1; }
    echo "Pozos: job $(pozos "${2:-0-$(( $(contar nvs) - 1 ))}")"
else
    [ -f parametros.json ] || { echo "No hay parametros.json: correr ./lanzar.sh sin argumentos"; exit 1; }
    sbatch --array="$1%${MAX_SIMULT}" job_array.sh
fi
