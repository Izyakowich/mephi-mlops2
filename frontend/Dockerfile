FROM alpine:3.24 AS assets
WORKDIR /src
COPY frontend/index.html .
RUN test -s index.html

FROM nginx/nginx-unprivileged:1.30.8-alpine
USER root
RUN apk upgrade --no-cache
USER 101
COPY --from=assets /src/index.html /usr/share/nginx/html/index.html
COPY frontend/nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 8080