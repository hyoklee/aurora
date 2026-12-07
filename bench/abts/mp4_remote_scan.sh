#!/bin/bash
# Frame count of every MP4 in 04_Results/04_Res_Video, from the container
# header only (ffprobe range-reads the presigned object-store URL).
# usage: mp4_remote_scan.sh <dataset.json> <out.csv>
ds=$1; out=$2; FFPROBE=${FFPROBE:-$HOME/miniconda3/envs/ffdev/bin/ffprobe}
echo "file,file_id,bytes,nb_frames,duration_s,fps,width,height,codec" > "$out"
python3 -c "
import json,sys; d=json.load(open('$ds'))
for f in sorted((x['dataFile'] for x in d['data']['latestVersion']['files'] if x.get('directoryLabel')=='04_Results/04_Res_Video'), key=lambda f:f['filename']):
    print(f['filename'], f['id'], f['filesize'])" |
while read name id size; do
  u=$(curl -s -m 60 -o /dev/null -w '%{redirect_url}' "https://rdr.kuleuven.be/api/access/datafile/$id")
  r=$(timeout 120 "$FFPROBE" -v error -select_streams v:0 -show_entries stream=nb_frames,duration,avg_frame_rate,width,height,codec_name -of csv=p=0:nk=1 "$u")
  # csv order: codec_name,width,height,avg_frame_rate,duration,nb_frames
  IFS=, read codec w h fps dur nb <<< "$r"
  echo "$name,$id,$size,$nb,$dur,$fps,$w,$h,$codec" | tee -a "$out"
  sleep 0.5
done
