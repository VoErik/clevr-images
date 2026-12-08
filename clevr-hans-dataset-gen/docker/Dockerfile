FROM python:3.5.2-slim

# 1. Point EOL Debian Jessie repos to archive.debian.org and bypass expired Release dates
RUN printf "deb http://archive.debian.org/debian/ jessie main\ndeb http://archive.debian.org/debian-security/ jessie/updates main\n" > /etc/apt/sources.list \
    && echo 'Acquire::Check-Valid-Until "false";' > /etc/apt/apt.conf.d/99no-check-valid-until \
    && apt-get update && apt-get install -y --force-yes --no-install-recommends \
    apt-utils git python3-virtualenv python3-dev python3-pip \
    libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 \
    unzip vim tmux wget bzip2 libgtk2.0-dev gcc \
    && rm -rf /var/lib/apt/lists/*

# 2. Pin Python 3.5-compatible releases (build numpy + cython before pycocotools)
RUN pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org \
    --upgrade "pip==20.3.4" "setuptools==50.3.2" "wheel==0.36.2" \
    && pip install --trusted-host pypi.org --trusted-host files.pythonhosted.org \
    "numpy==1.18.5" \
    "joblib==0.14.1" \
    "cython==0.29.36" \
    "opencv-python-headless==4.3.0.38" \
    "pycocotools==2.0.2" \
    "requests==2.25.1" \
    "pathlib==1.0.1"

# 3. Download Blender 2.78c from official release archive
RUN mkdir -p /local/ \
    && wget --no-check-certificate -q -O /tmp/blender.tar.bz2 \
    https://download.blender.org/release/Blender2.78/blender-2.78c-linux-glibc219-x86_64.tar.bz2 \
    && tar -xjf /tmp/blender.tar.bz2 -C /usr/bin/ \
    && rm -f /tmp/blender.tar.bz2

# 4. Register Blender shared libs and expose image_generation/ to Blender's Python 3.5
RUN cp /usr/bin/blender-2.78c-linux-glibc219-x86_64/lib/lib* /usr/local/lib/ && ldconfig \
    && echo 'alias blender="/usr/bin/blender-2.78c-linux-glibc219-x86_64/blender"' >> /etc/bash.bashrc \
    && echo "/home/workspace/clevr-hans-dataset-gen/image_generation" > \
    /usr/bin/blender-2.78c-linux-glibc219-x86_64/2.78/python/lib/python3.5/site-packages/clevr.pth

# 5. Prepare mount directory with write permissions for --user $(id -u):$(id -g)
RUN mkdir -p /home/workspace/clevr-hans-dataset-gen \
    && chmod -R 777 /home/workspace

ENV PYTHONPATH="${PYTHONPATH}:/home/workspace/clevr-hans-dataset-gen/image_generation"

WORKDIR /home/workspace/clevr-hans-dataset-gen/image_generation
CMD ["/bin/bash"]
