#!/bin/bash
set -eu
for s in 15150{7,8,9} 151510 151669 15167{0,1,2,3,4,5,6}; do
 test -s raw/$s.png || curl --retry 3 -fsSL "https://spatial-dlpfc.s3.us-east-2.amazonaws.com/images/${s}_tissue_hires_image.png" -o raw/$s.png
 test -s raw/$s.json || curl --retry 3 -fsSL "https://raw.githubusercontent.com/LieberInstitute/HumanPilot/master/10X/$s/scalefactors_json.json" -o raw/$s.json
done
