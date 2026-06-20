from setuptools import setup, find_packages

setup(
    name='crowdnav',
    version='0.0.1',
    packages=find_packages(include=['crowd_nav', 'crowd_nav.*', 'crowd_sim', 'crowd_sim.*']),
    install_requires=[
        'gitpython',
        'gym==0.18.0',
        'matplotlib==3.5.1',
        'numpy==1.21.5',
        'scipy',
        'torch',
        'torchvision',
    ],
    extras_require={
        'test': [
            'pylint',
            'pytest',
        ],
    },
)
