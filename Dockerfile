FROM golang:1.24 AS build
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY . .
RUN CGO_ENABLED=0 go build -trimpath -ldflags "-s -w" -o /out/pahara ./cmd/pahara

FROM gcr.io/distroless/static-debian12:nonroot
COPY --from=build /out/pahara /usr/local/bin/pahara
COPY pahara.example.yaml /etc/pahara/pahara.yaml
USER nonroot
EXPOSE 8080 9090
ENTRYPOINT ["/usr/local/bin/pahara"]
CMD ["serve", "-config", "/etc/pahara/pahara.yaml"]
