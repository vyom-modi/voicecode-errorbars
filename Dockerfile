# Everything the notebook needs, from Debian's prebuilt packages (nothing is compiled, nothing is pip-installed).
FROM debian:trixie-slim
RUN apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
      python3 python3-numpy python3-pandas python3-scipy python3-statsmodels python3-matplotlib \
      python3-ipykernel jupyter-nbconvert python3-nbclient \
      r-base-core r-cran-lme4 wamerican ca-certificates fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /work
