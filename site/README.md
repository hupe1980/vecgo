# Vecgo documentation

Use [Zola](https://www.getzola.org/) 0.23.6. Run these commands from the repository root.

```sh
just site-serve
just site-check
```

Open the URL printed by Zola. The check builds the site in `site/public/` and checks internal links. Run `zola --root site check` to include external links.

Edit guides in `content/`. Keep the quickstart program identical to `examples/basic/main.go`. Run `go test .` to verify both published copies. Use Zola content links so the production prefix `/vecgo/` is preserved.

Pushes to `main` validate site changes. After publishing the module, deploy the site with `gh workflow run pages.yml --ref main`.
