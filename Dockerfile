# Headless replication of "Safe, Task-Consistent Manipulation with Operational
# Space Control Barrier Functions" (IROS 2025). CPU only, no network at run time.
#
#   docker build -t oscbf .
#   docker run --rm --init --network none oscbf              # short check, a few minutes
#   docker run --rm --init --network none -v "$PWD/out:/out" oscbf all   # everything
#   docker run --rm --init --network none oscbf relax        # extra test of the soft constraints
FROM python:3.10.18-slim-bookworm
COPY docker/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY . /opt/oscbf
RUN pip install --no-cache-dir --no-deps -e /opt/oscbf \
    && useradd --create-home --uid 1001 demo \
    && mkdir /out && chown demo /out
ENV JAX_PLATFORMS=cpu MPLBACKEND=Agg OUT_DIR=/out PYTHONUNBUFFERED=1
WORKDIR /opt/oscbf
USER demo
ENTRYPOINT ["bash", "/opt/oscbf/docker/demo.sh"]
CMD ["short"]
