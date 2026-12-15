{
  description = "Explicit local ArcadeDB development runner";

  inputs.nixpkgs.url =
    "github:NixOS/nixpkgs/3016b4b15d13f3089db8a41ef937b13a9e33a8df";

  outputs = { self, nixpkgs }:
    let
      supportedSystems = [ "x86_64-linux" "aarch64-linux" ];
      forAllSystems = nixpkgs.lib.genAttrs supportedSystems;
    in {
      packages = forAllSystems (system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          version = "26.11.1";

          arcadedb = pkgs.stdenvNoCC.mkDerivation {
            pname = "arcadedb";
            inherit version;

            src = pkgs.fetchurl {
              url = "https://github.com/ArcadeData/arcadedb/releases/download/${version}/arcadedb-${version}-base.tar.gz";
              hash = "sha256-9DB8BiI8FO/ELlJoRaJB1SUrNrdJCLCOq/M4O5x7bIQ=";
            };

            dontBuild = true;

            installPhase = ''
              runHook preInstall
              mkdir -p "$out/share/arcadedb"
              cp -R . "$out/share/arcadedb"
              runHook postInstall
            '';

            meta = {
              description = "Multi-model database with graph support";
              homepage = "https://arcadedb.com/";
              license = pkgs.lib.licenses.asl20;
              platforms = supportedSystems;
            };
          };

          runner = pkgs.writeShellApplication {
            name = "connections-arcadedb";
            runtimeInputs = [
              pkgs.coreutils
              pkgs.gitMinimal
              pkgs.jdk21_headless
              pkgs.openssl
            ];
            text = ''
              umask 077

              if repo_root="$(${pkgs.gitMinimal}/bin/git rev-parse --show-toplevel 2>/dev/null)"; then
                :
              else
                repo_root="$PWD"
              fi

              state_dir="''${ARCADEDB_DEV_STATE_DIR:-$repo_root/.local/arcadedb}"
              password_file="''${ARCADEDB_ROOT_PASSWORD_FILE:-$state_dir/root-password}"

              mkdir -p \
                "$state_dir/backups" \
                "$state_dir/config" \
                "$state_dir/databases" \
                "$state_dir/logs"

              if [[ ! -s "$password_file" ]]; then
                mkdir -p "$(dirname "$password_file")"
                ${pkgs.openssl}/bin/openssl rand -base64 24 > "$password_file"
                chmod 600 "$password_file"
                echo "Generated an ArcadeDB development password at $password_file"
              fi

              export ARCADEDB_HOME=${arcadedb}/share/arcadedb
              export JAVA_HOME=${pkgs.jdk21_headless}
              export ARCADEDB_LOG_DIR="$state_dir/logs"
              export ARCADEDB_PID="$state_dir/arcadedb.pid"
              export ARCADEDB_OPTS_MEMORY="''${ARCADEDB_OPTS_MEMORY:--Xms128m -Xmx2048m}"

              local_settings="-Darcadedb.server.rootPath=$state_dir"
              local_settings+=" -Darcadedb.server.databaseDirectory=$state_dir/databases"
              local_settings+=" -Darcadedb.server.backupDirectory=$state_dir/backups"
              local_settings+=" -Darcadedb.server.configDirectory=$state_dir/config"
              local_settings+=" -Darcadedb.server.logsDirectory=$state_dir/logs"
              local_settings+=" -Darcadedb.server.rootPasswordPath=$password_file"
              local_settings+=" -Darcadedb.server.httpIncomingHost=127.0.0.1"
              local_settings+=" -Darcadedb.server.httpIncomingPort=''${ARCADEDB_HTTP_PORT:-2480}"
              local_settings+=" -Darcadedb.server.mode=development"
              local_settings+=" -Darcadedb.support.autoRegister=false"
              export ARCADEDB_SETTINGS="$local_settings ''${ARCADEDB_SETTINGS:-}"

              echo "Starting ArcadeDB on http://127.0.0.1:''${ARCADEDB_HTTP_PORT:-2480}"
              echo "State directory: $state_dir"
              echo "Password file: $password_file"

              exec "$ARCADEDB_HOME/bin/server.sh"
            '';
          };
        in {
          inherit arcadedb;
          default = runner;
        });

      apps = forAllSystems (system: {
        default = {
          type = "app";
          program = "${self.packages.${system}.default}/bin/connections-arcadedb";
          meta.description = "Run the repository-local ArcadeDB development server";
        };
      });

      devShells = forAllSystems (system: {
        default = nixpkgs.legacyPackages.${system}.mkShell {
          packages = [ self.packages.${system}.default ];
        };
      });
    };
}
