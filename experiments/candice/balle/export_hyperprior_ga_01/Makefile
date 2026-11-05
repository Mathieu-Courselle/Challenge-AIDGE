CC := gcc
#CCFLAGS := ${CCFLAGS} -O2 -Wall -Wextra -MMD -fopenmp
CCFLAGS := ${CCFLAGS} -g -O0 -Wall -Wextra -MMD -fopenmp
LDFLAGS := ${LDFLAGS} -fopenmp -lm
OBJDIR := build
DNNDIR := dnn
BINDIR := bin
TARGET := $(BINDIR)/run_export


INCLUDE_DIRS :=-I. -I./include -I./${DNNDIR} -I./${DNNDIR}/include -I./${DNNDIR}/layers -I./${DNNDIR}/parameters
SRCS := $(filter-out ./benchmark.c,$(shell find . -iname "*.c"))
OBJS := $(patsubst %.c, ${OBJDIR}/%.o, ${SRCS})
DEPENDENCIES := $(patsubst %.o, %.d, ${OBJS})

all: build

build: ${OBJS}
	@mkdir -p $(dir ${TARGET})
	${CC} ${OBJS} ${LDFLAGS} -o ${TARGET}

${OBJDIR}/%.o: %.c
	@mkdir -p $(dir $@)
	${CC} ${CCFLAGS} ${INCLUDE_DIRS} -c $< -o $@

clean:
	if [ -d "$(OBJDIR)" ]; then rm -rf $(OBJDIR); fi
	if [ -d "$(BINDIR)" ]; then rm -rf $(BINDIR); fi


-include $(DEPENDENCIES)

.PHONY: benchmark
benchmark:
	@mkdir -p $(BINDIR)
	$(CC) $(CCFLAGS) $(INCLUDE_DIRS) benchmark.c dnn/src/forward.c src/libdnn.c $(LDFLAGS) -o $(BINDIR)/benchmark
