FROM alpine:3.21 AS assets
WORKDIR /src
COPY frontend/index.html .
RUN test -s index.html
FROM nginxinc/nginx-unprivileged:1.27-alpine
COPY --from=assets /src/index.html /usr/share/nginx/html/index.html
COPY frontend/nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 8080
