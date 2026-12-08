FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    wget curl xz-utils ca-certificates \
    libxi6 libxxf86vm1 libxfixes3 libxrender1 libxkbcommon0 libsm6 libgl1 libegl1 libgles2 libxext6 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Newest Blender 4.2 LTS release
RUN BASE=https://download.blender.org/release/Blender4.2/ \
 && FILE=$(curl -s $BASE | grep -o 'blender-4\.2\.[0-9]*-linux-x64\.tar\.xz' | sort -uV | tail -1) \
 && wget -q ${BASE}${FILE} \
 && mkdir -p /opt/blender && tar -xf ${FILE} -C /opt/blender --strip-components=1 \
 && rm ${FILE} && ln -s /opt/blender/blender /usr/local/bin/blender

RUN pip install --no-cache-dir fastapi uvicorn python-multipart mediapipe opencv-python-headless numpy

RUN mkdir -p /models \
 && wget -q -O /models/pose_landmarker_full.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task \
 && wget -q -O /models/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task

WORKDIR /app
COPY server.py auto_rig.py index.html ./
RUN useradd -m rigger && mkdir -p /data/jobs && chown -R rigger /data /app
USER rigger

ENV JOBS_DIR=/data/jobs MAX_PARALLEL=1 MAX_UPLOAD_MB=80 JOB_TTL_MIN=60 PER_IP_PER_HOUR=20
EXPOSE 8000
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
