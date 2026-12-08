"""Configure compiler paths without spaces inside an isolated conda environment."""
import importlib
import pathlib
import sys
import sysconfig


def main():
    prefix=pathlib.Path(sys.prefix).resolve()
    if prefix.name!='.venv-graphormer':
        raise SystemExit('Run using .venv-graphormer/bin/python only')
    alias=pathlib.Path('/tmp/graphormer-env')
    if alias.is_symlink():
        if alias.resolve()!=prefix:raise SystemExit('Existing /tmp/graphormer-env points elsewhere')
    elif alias.exists():raise SystemExit('Refusing to replace existing /tmp/graphormer-env')
    else:alias.symlink_to(prefix,target_is_directory=True)
    source=importlib.import_module(sysconfig._get_sysconfigdata_name())
    values={k:v.replace(str(prefix),str(alias)) if isinstance(v,str) else v for k,v in source.build_time_vars.items()}
    pathlib.Path('/tmp/_graphormer_sysconfig.py').write_text('build_time_vars = '+repr(values))

if __name__=='__main__':main()
