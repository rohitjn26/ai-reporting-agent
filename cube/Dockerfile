FROM cubejs/cube:v1.6.40

WORKDIR /

# the lockfile pins every transitive version: a fresh `npm install` once resolved a
# package version the registry no longer serves, and the image stopped building
COPY package.json package-lock.json ./
RUN npm ci

COPY cube-conf/ .
COPY data-models/ data-models/

EXPOSE 4000

CMD ["cubejs", "server"]
