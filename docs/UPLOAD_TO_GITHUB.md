# Uploading this package to GitHub

Extract the ZIP and use the contents of its `goce/` directory as the repository root. This places `README.md`, `LICENSE`, and `CITATION.cff` where GitHub expects them.

## With Git

Create an empty repository on GitHub, for example named `goce`. Leave its README, license, and ignore-file options unset because this package already contains those files. Then, from the extracted `goce/` directory:

```sh
git init -b main
git add .
git commit -m "Add GOCE code, examples, and paper results"
git remote add origin https://github.com/YOUR-USERNAME/goce.git
git push -u origin main
```

Replace `YOUR-USERNAME` and the repository name in the remote URL with your actual GitHub repository. These commands are instructions for your local machine; no remote repository has been created or uploaded as part of this package.

GitHub Desktop is another option: add the extracted folder as a local repository, create the initial commit, and choose **Publish repository** with your preferred visibility.

## Browser upload

GitHub's browser uploader accepts at most 100 files in one upload and limits individual files to 25 MiB. This package contains many small files, so Git or GitHub Desktop is usually easier. If using the browser, upload the extracted directories in batches and include the hidden `.github/`, `.gitignore`, and `.gitattributes` entries.

The large simulation caches are excluded. The packaged files fit below the browser's per-file limit; no Git LFS configuration is needed for this initial package.

## After upload

1. Check that the README renders and the paper links open.
2. Check the **Actions** tab for the quick-check workflow. It runs examples and saved-data checks, not the full paper studies.
3. Add your actual repository URL to `CITATION.cff` using the `repository-code` field. Add the article DOI and final publication details when they exist.
4. If making a release, choose a tag and update the citation/version metadata consistently. A DOI from an archive can then be added to the citation metadata; none is assumed here.

The code uses the MIT license chosen for this package. The manuscript keeps its existing rights, as stated in `NOTICE.md` and `paper/RIGHTS.md`.

## References

- [GitHub: adding files](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository)
- [GitHub: large-file limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)
- [GitHub: citation files](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-citation-files)
